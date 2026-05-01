#!/usr/bin/env python3
import argparse
import csv
import math
import os
import tempfile
import time
from dataclasses import dataclass
from typing import List, Tuple, Dict, Any

import torch
import torch.multiprocessing as mp

# ---- Triton ----
try:
    import triton
    import triton.language as tl
except Exception as e:
    raise RuntimeError(
        "Triton is required for this script. Install it in your environment "
        "and ensure you're running on CUDA.\n"
        f"Import error: {e!r}"
    )

torch.set_default_dtype(torch.float64)

IMPLEMENTATION = os.environ.get("CWT_IMPL", "PyTorch (Triton)")
MACHINE = os.environ.get("CWT_MACHINE", "UnknownMachine")
BACKEND = os.environ.get("CWT_BACKEND", "CUDA")


# -------------------------
# Utilities
# -------------------------
def select_gpus(requested: int) -> List[int]:
    n = torch.cuda.device_count()
    if n <= 0:
        raise RuntimeError("No CUDA devices detected.")
    if requested is None or requested <= 0:
        return list(range(n))
    return list(range(min(requested, n)))


def build_test_signal(N: int) -> torch.Tensor:
    pi = math.pi
    x = torch.linspace(0.0, 1.0, N)
    fx = (
        torch.sin(40 * pi * x) * torch.exp(-100 * pi * (x - 2) ** 2)
        + (torch.sin(40 * pi * x) + 2 * torch.cos(160 * pi * x)) * torch.exp(-50 * pi * (x - 0.5) ** 2)
        + 2 * torch.sin(160 * pi * x) * torch.exp(-100 * pi * (x - 0.8) ** 2)
    )
    return fx


def make_scale_tasks(A: int, num_tasks: int) -> List[Tuple[int, int]]:
    num_tasks = max(1, min(num_tasks, A))
    base = A // num_tasks
    rem = A % num_tasks
    tasks = []
    a = 0
    for i in range(num_tasks):
        cnt = base + (1 if i < rem else 0)
        if cnt <= 0:
            continue
        tasks.append((a, a + cnt))
        a += cnt
    return tasks


def assign_tasks_round_robin(tasks: List[Tuple[int, int]], gpu_ids: List[int]) -> Dict[int, List[Tuple[int, int]]]:
    assigned = {dev: [] for dev in gpu_ids}
    for i, t in enumerate(tasks):
        dev = gpu_ids[i % len(gpu_ids)]
        assigned[dev].append(t)
    return assigned


def gflops_matmul_like(B: int, A: int, N: int, seconds: float) -> float:
    flops = 2.0 * B * A * (N * N)
    return flops / seconds / 1e9 if seconds > 0 else float("inf")


# -------------------------
# Triton kernels
# -------------------------

@triton.jit
def _mexican_hat(x):
    x2 = x * x
    return (1.0 - x2) * tl.exp(-0.5 * x2)


@triton.jit
def cwt_forward_kernel(
    fx_ptr,               # [B, N]
    out_ptr,              # [B, A_local, N]
    B: tl.constexpr,
    N: tl.constexpr,
    A_local: tl.constexpr,
    a0: tl.constexpr,

    scale_min: tl.constexpr,   # float
    scale_da: tl.constexpr,    # float
    dt: tl.constexpr,          # float (translation spacing)

    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Program ids
    pid_n = tl.program_id(0)        # n tile
    pid_a = tl.program_id(1)        # local scale index within shard
    pid_b = tl.program_id(2)        # batch

    n0 = pid_n * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    n_mask = n < N

    a_local = pid_a
    a_idx = a0 + a_local
    aval = scale_min + (a_idx.to(tl.float64)) * scale_da  # float64 arithmetic for stability

    inv_sqrt_a = 1.0 / tl.sqrt(aval)

    # Accumulator for a tile of N
    acc = tl.zeros([BLOCK_N], dtype=tl.float64)

    # Reduce over k in blocks
    for k0 in range(0, N, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < N

        fx_k = tl.load(fx_ptr + pid_b * N + k, mask=k_mask, other=0.0).to(tl.float64)  # [BLOCK_K]

        # Compute x = ((t_k - t_n) / a) where t is uniform => (k-n)*dt / a
        # Broadcast: k[:,None] - n[None,:]
        kk = k[:, None].to(tl.float64)
        nn = n[None, :].to(tl.float64)
        x = (kk - nn) * dt / aval

        w = inv_sqrt_a * _mexican_hat(x)  # [BLOCK_K, BLOCK_N]
        # Multiply by fx_k[:,None] and sum over k
        prod = fx_k[:, None] * w
        acc += tl.sum(prod, axis=0)

    # Write output
    out_off = (pid_b * A_local + a_local) * N + n
    tl.store(out_ptr + out_off, acc * dt, mask=n_mask)

@triton.jit
def cwt_inverse_atomic_kernel(
    cwt_ptr,              # [B, A_local, N]
    out_ptr,              # [B, N] (partial; atomically accumulated)
    B: tl.constexpr,
    N: tl.constexpr,
    A_local: tl.constexpr,
    a0: tl.constexpr,

    scale_min: tl.constexpr,
    scale_da: tl.constexpr,
    dt: tl.constexpr,          # == db
    Cpsi: tl.constexpr,

    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # Grid: (n_tiles, A_local, B)
    pid_n = tl.program_id(0)
    pid_a = tl.program_id(1)   # local scale index within shard
    pid_b = tl.program_id(2)

    n0 = pid_n * BLOCK_N
    n = n0 + tl.arange(0, BLOCK_N)
    n_mask = n < N

    a_local = pid_a
    a_idx = a0 + a_local

    # scale value for this scale index
    aval = scale_min + (a_idx.to(tl.float64)) * scale_da
    inv_sqrt_a = 1.0 / tl.sqrt(aval)
    coeff = (dt * scale_da) / (Cpsi * aval * aval)

    acc = tl.zeros([BLOCK_N], dtype=tl.float64)

    # Reduce over k in blocks
    for k0 in range(0, N, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        k_mask = k < N

        # load cwt[b, a_local, k]
        cwt_k = tl.load(
            cwt_ptr + (pid_b * A_local + a_local) * N + k,
            mask=k_mask,
            other=0.0,
        ).to(tl.float64)

        # x = (k - n)*dt / aval  (uniform translation grid)
        kk = k[:, None].to(tl.float64)
        nn = n[None, :].to(tl.float64)
        x = (kk - nn) * dt / aval

        w = inv_sqrt_a * _mexican_hat(x)           # [BLOCK_K, BLOCK_N]
        acc += tl.sum(cwt_k[:, None] * w, axis=0)  # sum over k

    # Atomic add contribution of this scale into out[b, n]
    out_off = pid_b * N + n
    tl.atomic_add(out_ptr + out_off, acc * coeff, mask=n_mask)

def triton_forward_shard(
    fx: torch.Tensor,  # [B,N] on CUDA
    N: int,
    B: int,
    a0: int,
    a1: int,
    scale_min: float,
    scale_da: float,
    dt: float,
) -> torch.Tensor:
    A_local = a1 - a0
    out = torch.empty((B, A_local, N), device=fx.device, dtype=torch.float64)

    # Grid: (n_tiles, A_local, B)
    BLOCK_N = 128
    BLOCK_K = 128
    grid = (triton.cdiv(N, BLOCK_N), A_local, B)

    cwt_forward_kernel[grid](
        fx, out,
        B=B, N=N, A_local=A_local, a0=a0,
        scale_min=scale_min, scale_da=scale_da, dt=dt,
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out


def triton_inverse_shard_partial(
    cwt_shard: torch.Tensor,  # [B,A_local,N] on CUDA
    N: int,
    B: int,
    a0: int,
    scale_min: float,
    scale_da: float,
    dt: float,
    Cpsi: float,
) -> torch.Tensor:
    A_local = cwt_shard.shape[1]
    out = torch.zeros((B, N), device=cwt_shard.device, dtype=torch.float64)

    BLOCK_N = 128
    BLOCK_K = 128

    # Grid: (n_tiles, A_local, B)
    grid = (triton.cdiv(N, BLOCK_N), A_local, B)

    cwt_inverse_atomic_kernel[grid](
        cwt_shard, out,
        B=B, N=N, A_local=A_local, a0=a0,
        scale_min=scale_min, scale_da=scale_da, dt=dt, Cpsi=Cpsi,
        BLOCK_N=BLOCK_N, BLOCK_K=BLOCK_K,
        num_warps=4,
    )
    return out

# -------------------------
# Workers
# -------------------------
def _forward_worker_triton(
    device_id: int,
    worker_id: int,
    fx_cpu: torch.Tensor,   # [B,N] CPU
    N: int,
    B: int,
    tasks_for_this_gpu: List[Tuple[int, int]],
    out_path: str,
    scale_min: float,
    scale_da: float,
    dt: float,
):
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")
        fx = fx_cpu.to(device, non_blocking=True)

        # Timing (GPU time measured as wall on this process; close enough for per-worker)
        torch.cuda.synchronize()
        t0 = time.perf_counter()

        task_outputs: List[Tuple[int, int, torch.Tensor]] = []
        for (a0, a1) in tasks_for_this_gpu:
            cwt_local = triton_forward_shard(
                fx=fx, N=N, B=B,
                a0=a0, a1=a1,
                scale_min=scale_min, scale_da=scale_da, dt=dt
            )
            task_outputs.append((a0, a1, cwt_local.detach().cpu()))

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_s = t1 - t0

        torch.save(
            {
                "worker_id": worker_id,
                "device_id": device_id,
                "B": int(B),
                "N": int(N),
                "gpu_time_s": float(gpu_s),
                "tasks": task_outputs,
            },
            out_path,
        )
    except Exception as e:
        torch.save({"worker_id": worker_id, "device_id": device_id, "error": repr(e)}, out_path)
        raise


def _inverse_worker_triton(
    device_id: int,
    worker_id: int,
    cwt_cpu: torch.Tensor,  # [B,A,N] CPU
    N: int,
    B: int,
    tasks_for_this_gpu: List[Tuple[int, int]],
    out_path: str,
    scale_min: float,
    scale_da: float,
    dt: float,
    Cpsi: float,
):
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")
        cwt_all = cwt_cpu.to(device, non_blocking=True)

        torch.cuda.synchronize()
        t0 = time.perf_counter()

        out_partial = torch.zeros((B, N), device=device, dtype=torch.float64)

        # Each shard contributes; compute partial and accumulate on GPU
        for (a0, a1) in tasks_for_this_gpu:
            shard = cwt_all[:, a0:a1, :].contiguous()
            part = triton_inverse_shard_partial(
                cwt_shard=shard,
                N=N, B=B, a0=a0,
                scale_min=scale_min, scale_da=scale_da,
                dt=dt, Cpsi=Cpsi,
            )
            out_partial += part

        torch.cuda.synchronize()
        t1 = time.perf_counter()
        gpu_s = t1 - t0

        torch.save(
            {
                "worker_id": worker_id,
                "device_id": device_id,
                "gpu_time_s": float(gpu_s),
                "out_partial": out_partial.detach().cpu(),
            },
            out_path,
        )
    except Exception as e:
        torch.save({"worker_id": worker_id, "device_id": device_id, "error": repr(e)}, out_path)
        raise


# -------------------------
# Multi-GPU orchestration
# -------------------------
def forward_multi_gpu_triton(
    fx: torch.Tensor,  # [B,N] CPU
    gpu_ids: List[int],
    num_tasks: int,
    tmpdir: str,
    scale_min: float,
    scale_da: float,
    dt: float,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float]:
    fx_cpu = fx.detach().contiguous().cpu()
    B, N = fx_cpu.shape
    A = N

    tasks = make_scale_tasks(A, num_tasks)
    assigned = assign_tasks_round_robin(tasks, gpu_ids)

    out_files = []
    procs = []
    stats: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    for worker_id, dev in enumerate(gpu_ids):
        out_path = os.path.join(tmpdir, f"fwd_worker_{worker_id}.pt")
        out_files.append(out_path)
        p = mp.Process(
            target=_forward_worker_triton,
            args=(dev, worker_id, fx_cpu, N, B, assigned[dev], out_path, scale_min, scale_da, dt),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Forward worker exited with code {p.exitcode}")

    cwt = torch.empty((B, A, N), dtype=fx_cpu.dtype)
    for path in out_files:
        payload = torch.load(path, map_location="cpu")
        if "error" in payload:
            raise RuntimeError(f"Forward worker failed: {payload['error']}")
        stats.append(
            {
                "worker_id": payload["worker_id"],
                "device_id": payload["device_id"],
                "gpu_time_s": payload["gpu_time_s"],
                "num_tasks": len(payload["tasks"]),
            }
        )
        for (a0, a1, block) in payload["tasks"]:
            cwt[:, a0:a1, :] = block

    wall = time.perf_counter() - t0
    stats.sort(key=lambda d: d["worker_id"])
    return cwt, stats, wall


def inverse_multi_gpu_triton(
    cwt: torch.Tensor,  # [B,A,N] CPU
    gpu_ids: List[int],
    num_tasks: int,
    tmpdir: str,
    scale_min: float,
    scale_da: float,
    dt: float,
    Cpsi: float,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float]:
    cwt_cpu = cwt.detach().contiguous().cpu()
    B, A, N = cwt_cpu.shape

    tasks = make_scale_tasks(A, num_tasks)
    assigned = assign_tasks_round_robin(tasks, gpu_ids)

    out_files = []
    procs = []
    stats: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    for worker_id, dev in enumerate(gpu_ids):
        out_path = os.path.join(tmpdir, f"inv_worker_{worker_id}.pt")
        out_files.append(out_path)
        p = mp.Process(
            target=_inverse_worker_triton,
            args=(dev, worker_id, cwt_cpu, N, B, assigned[dev], out_path, scale_min, scale_da, dt, Cpsi),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Inverse worker exited with code {p.exitcode}")

    out = torch.zeros((B, N), dtype=cwt_cpu.dtype)
    for path in out_files:
        payload = torch.load(path, map_location="cpu")
        if "error" in payload:
            raise RuntimeError(f"Inverse worker failed: {payload['error']}")
        stats.append(
            {
                "worker_id": payload["worker_id"],
                "device_id": payload["device_id"],
                "gpu_time_s": payload["gpu_time_s"],
            }
        )
        out += payload["out_partial"]

    wall = time.perf_counter() - t0
    stats.sort(key=lambda d: d["worker_id"])
    return out, stats, wall


# -------------------------
# Experiment harness
# -------------------------
def run_once(N: int, B: int, gpus: int, tasks_per_dev: int, tmpdir: str) -> Dict[str, Any]:
    gpu_ids = select_gpus(gpus)
    D = len(gpu_ids)

    fx_1d = build_test_signal(N)
    fx = fx_1d.unsqueeze(0).repeat(B, 1)

    A = N

    # Match your linspace grids exactly
    scale_min = 0.01
    scale_max = 0.10
    scale_da = (scale_max - scale_min) / (A - 1) if A > 1 else 0.0

    t_min = -1.0
    t_max = 1.0
    dt = (t_max - t_min) / (N - 1) if N > 1 else 0.0

    num_tasks = max(D, tasks_per_dev * D)

    cwt, fwd_stats, fwd_wall = forward_multi_gpu_triton(
        fx=fx, gpu_ids=gpu_ids, num_tasks=num_tasks, tmpdir=tmpdir,
        scale_min=scale_min, scale_da=scale_da, dt=dt
    )

    Cpsi = 2.0 * math.pi / 3.0
    out, inv_stats, inv_wall = inverse_multi_gpu_triton(
        cwt=cwt, gpu_ids=gpu_ids, num_tasks=num_tasks, tmpdir=tmpdir,
        scale_min=scale_min, scale_da=scale_da, dt=dt, Cpsi=Cpsi
    )

    rel_err = (torch.norm(fx - out) / torch.norm(fx)).item()

    return {
        "N": N,
        "B": B,
        "A": A,
        "devices": D,
        "tasks_total": len(make_scale_tasks(A, num_tasks)),
        "tasks_per_dev": tasks_per_dev,
        "fwd_wall_s": fwd_wall,
        "inv_wall_s": inv_wall,
        "total_wall_s": fwd_wall + inv_wall,
        "fwd_gflops": gflops_matmul_like(B, A, N, fwd_wall),
        "inv_gflops": gflops_matmul_like(B, A, N, inv_wall),
        "total_gflops": (4.0 * B * A * (N * N)) / (fwd_wall + inv_wall) / 1e9 if (fwd_wall + inv_wall) > 0 else float("inf"),
        "rel_err": rel_err,
        "fwd_worker_stats": fwd_stats,
        "inv_worker_stats": inv_stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=4096)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=0, help="0=all GPUs; otherwise first K GPUs")
    ap.add_argument("--tasks_per_dev", type=int, default=1, help="total tasks = max(D, tasks_per_dev*D)")
    ap.add_argument("--sweep", type=str, default="", help="comma list like 1,2,4,8 (tasks_per_dev sweep)")
    ap.add_argument("--csv", type=str, default="cwt_results.csv")
    ap.add_argument("--tmpdir", type=str, default="", help="override temp dir for worker outputs")
    args = ap.parse_args()

    if args.tmpdir:
        os.makedirs(args.tmpdir, exist_ok=True)
        tmpdir = args.tmpdir
    else:
        tmpdir = tempfile.mkdtemp(prefix="cwt_triton_tasks_")

    sweep = []
    if args.sweep.strip():
        sweep = [int(x) for x in args.sweep.split(",") if x.strip()]
    else:
        sweep = [args.tasks_per_dev]

    fieldnames = [
        "implementation","machine","backend",
        "N","B","A","devices","tasks_per_dev","tasks_total",
        "fwd_wall_s","inv_wall_s","total_wall_s",
        "fwd_gflops","inv_gflops","total_gflops","rel_err"
    ]

    rows = []
    for tpd in sweep:
        r = run_once(args.samples, args.batch, args.gpus, tpd, tmpdir)
        print(f"\nD={r['devices']} tasks_total={r['tasks_total']} (tasks/dev={tpd})")
        print(f"  forward_wall_s={r['fwd_wall_s']:.6f}  GFLOP/s≈{r['fwd_gflops']:.2f}")
        print(f"  inverse_wall_s={r['inv_wall_s']:.6f}  GFLOP/s≈{r['inv_gflops']:.2f}")
        print(f"  total_wall_s={r['total_wall_s']:.6f}    GFLOP/s≈{r['total_gflops']:.2f}")
        print(f"  rel_err={r['rel_err']:.6e}")

        row = {
            "implementation": IMPLEMENTATION,
            "machine": MACHINE,
            "backend": BACKEND,
            "N": r["N"],
            "B": r["B"],
            "A": r["A"],
            "devices": r["devices"],
            "tasks_per_dev": r["tasks_per_dev"],
            "tasks_total": r["tasks_total"],
            "fwd_wall_s": r["fwd_wall_s"],
            "inv_wall_s": r["inv_wall_s"],
            "total_wall_s": r["total_wall_s"],
            "fwd_gflops": r["fwd_gflops"],
            "inv_gflops": r["inv_gflops"],
            "total_gflops": r["total_gflops"],
            "rel_err": r["rel_err"],
        }
        rows.append(row)

    csv_exists = os.path.exists(args.csv)
    with open(args.csv, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not csv_exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)

    print(f"\nAppended results CSV: {os.path.abspath(args.csv)}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
