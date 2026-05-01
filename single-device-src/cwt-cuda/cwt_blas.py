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

torch.set_default_dtype(torch.float64)

IMPLEMENTATION = os.environ.get("CWT_IMPL", "PyTorch (BLAS)")
MACHINE = os.environ.get("CWT_MACHINE", "UnknownMachine")
BACKEND = os.environ.get("CWT_BACKEND", "UnknownBackend")


@dataclass
class Tiling:
    block_a: int = 8     # scales per tile
    block_n: int = 256   # translations/output columns per tile


def mexican_hat(x: torch.Tensor) -> torch.Tensor:
    x2 = x * x
    return (1.0 - x2) * torch.exp(-0.5 * x2)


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
    """
    Returns list of (a_begin, a_end) contiguous blocks covering [0, A).
    num_tasks is clamped to [1, A].
    """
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


def gflops_phase(B: int, A: int, N: int, seconds: float) -> float:
    flops = 2.0 * B * A * (N * N)
    return flops / seconds / 1e9 if seconds > 0 else float("inf")


def gflops_total(B: int, A: int, N: int, seconds: float) -> float:
    flops = 4.0 * B * A * (N * N)
    return flops / seconds / 1e9 if seconds > 0 else float("inf")


def rel_err_l2(fx: torch.Tensor, out: torch.Tensor) -> float:
    # Matches your PyTorch: norm(fx-out)/norm(fx)
    return (torch.norm(fx - out) / torch.norm(fx)).item()


@torch.no_grad()
def forward_blocked_blas(
    fx: torch.Tensor,              # (B,N) on device
    scales_block: torch.Tensor,     # (Ab,) on device
    t: torch.Tensor,               # (N,) on device
    block_n: int,
) -> torch.Tensor:
    """
    Compute CWT forward for a block of scales using blocked einsum:
      cwt[b,a,n] = sum_k fx[b,k] * daughter[a,k,n] * dt

    returns: (B, Ab, N) on device
    """
    B, N = fx.shape
    Ab = scales_block.numel()

    dt = t[1] - t[0]
    inv_sqrt = (1.0 / torch.sqrt(scales_block)).view(Ab, 1, 1)  # (Ab,1,1)
    out = torch.empty((B, Ab, N), device=fx.device, dtype=fx.dtype)

    # Tile over output translation index n
    for n0 in range(0, N, block_n):
        n1 = min(N, n0 + block_n)
        # diff[k, n] = t[k] - t[n]
        diff_tile = t.view(N, 1) - t[n0:n1].view(1, n1 - n0)  # (N, Nt)
        # x[a,k,n] = diff[k,n] / scale[a]
        x = diff_tile.unsqueeze(0) / scales_block.view(Ab, 1, 1)              # (Ab, N, Nt)
        daughter = inv_sqrt * mexican_hat(x)                                   # (Ab, N, Nt)

        # out[b,a,n] = sum_k fx[b,k] * daughter[a,k,n]
        tile = torch.einsum("bk,akn->ban", fx, daughter) * dt                  # (B, Ab, Nt)
        out[:, :, n0:n1] = tile

    return out


@torch.no_grad()
def inverse_blocked_blas_partial(
    cwt_block: torch.Tensor,        # (B, Ab, N) on device
    scales_block: torch.Tensor,     # (Ab,) on device
    t: torch.Tensor,               # (N,) on device
    da: torch.Tensor,              # scalar on device
    block_n: int,
) -> torch.Tensor:
    """
    Compute inverse contribution from a block of scales:
      out[b,n] += sum_a ( (db*da)/(Cpsi*a^2) * sum_k cwt[b,a,k] * daughter[a,k,n] )

    returns: out_partial (B, N) on device
    """
    B, Ab, N = cwt_block.shape
    db = t[1] - t[0]
    Cpsi = 2 * torch.pi / 3

    inv_sqrt = (1.0 / torch.sqrt(scales_block)).view(Ab, 1, 1)      # (Ab,1,1)
    coeff = (db * da) / (Cpsi * (scales_block ** 2))                # (Ab,)

    out_part = torch.zeros((B, N), device=cwt_block.device, dtype=cwt_block.dtype)

    for n0 in range(0, N, block_n):
        n1 = min(N, n0 + block_n)
        diff_tile = t.view(N, 1) - t[n0:n1].view(1, n1 - n0)                # (N, Nt)
        x = diff_tile.unsqueeze(0) / scales_block.view(Ab, 1, 1)            # (Ab, N, Nt)
        daughter = inv_sqrt * mexican_hat(x)                                 # (Ab, N, Nt)

        # tmp[b,a,n] = sum_k cwt[b,a,k] * daughter[a,k,n]
        tmp = torch.einsum("bak,akn->ban", cwt_block, daughter)              # (B, Ab, Nt)
        tile = (tmp * coeff.view(1, Ab, 1)).sum(dim=1)                       # (B, Nt)
        out_part[:, n0:n1] += tile

    return out_part


def _forward_worker_blas(
    device_id: int,
    worker_id: int,
    fx_cpu: torch.Tensor,             # (B,N)
    scales_cpu: torch.Tensor,         # (A,)
    trans_cpu: torch.Tensor,          # (N,)
    tasks_for_this_gpu: List[Tuple[int, int]],
    tiling: Tiling,
    out_path: str,
):
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")

        fx = fx_cpu.to(device, non_blocking=True)
        scales_all = scales_cpu.to(device, non_blocking=True)
        t = trans_cpu.to(device, non_blocking=True)

        B, N = fx.shape
        A = scales_all.numel()

        # Time only device compute (excluding spawn + disk IO)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_evt.record()

        task_outputs: List[Tuple[int, int, torch.Tensor]] = []

        # Process each assigned task as scale blocks; inside each, tile scales (block_a)
        for (a0, a1) in tasks_for_this_gpu:
            blocks = []
            for s0 in range(a0, a1, tiling.block_a):
                s1 = min(a1, s0 + tiling.block_a)
                scales_blk = scales_all[s0:s1]
                cwt_blk = forward_blocked_blas(fx, scales_blk, t, block_n=tiling.block_n)  # (B, Ab, N)
                blocks.append((s0, s1, cwt_blk))

            # Stitch task local block on GPU then move to CPU once (reduces host transfers)
            # Allocate (B, a_count, N) for the whole task range and fill.
            a_count = a1 - a0
            cwt_task = torch.empty((B, a_count, N), device=device, dtype=fx.dtype)
            for (s0, s1, cwt_blk) in blocks:
                cwt_task[:, (s0 - a0):(s1 - a0), :] = cwt_blk

            task_outputs.append((a0, a1, cwt_task.detach().cpu()))

        end_evt.record()
        torch.cuda.synchronize()
        gpu_s = float(start_evt.elapsed_time(end_evt)) / 1e3

        torch.save(
            {
                "worker_id": worker_id,
                "device_id": device_id,
                "B": int(B),
                "N": int(N),
                "A": int(A),
                "gpu_time_s": gpu_s,
                "tasks": task_outputs,  # list of (a0,a1,tensor[B, A_local, N]) on CPU
            },
            out_path,
        )
    except Exception as e:
        torch.save({"worker_id": worker_id, "device_id": device_id, "error": repr(e)}, out_path)
        raise


def forward_multi_gpu_blas(
    fx: torch.Tensor,
    scales: torch.Tensor,
    translations: torch.Tensor,
    gpu_ids: List[int],
    num_tasks: int,
    tiling: Tiling,
    tmpdir: str,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float, List[str]]:
    """
    Returns:
      cwt_cpu (B,A,N)
      per_worker_stats
      wall_time_s (spawn+compute+gather)
      forward_worker_files (one per worker) for resident inverse
    """
    fx_cpu = fx.detach().contiguous().cpu()
    scales_cpu = scales.detach().contiguous().cpu()
    trans_cpu = translations.detach().contiguous().cpu()

    A = scales_cpu.numel()
    tasks = make_scale_tasks(A, num_tasks)
    assigned = assign_tasks_round_robin(tasks, gpu_ids)

    out_files: List[str] = []
    procs: List[mp.Process] = []
    stats: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    for worker_id, dev in enumerate(gpu_ids):
        out_path = os.path.join(tmpdir, f"blas_fwd_worker_{worker_id}.pt")
        out_files.append(out_path)
        p = mp.Process(
            target=_forward_worker_blas,
            args=(dev, worker_id, fx_cpu, scales_cpu, trans_cpu, assigned[dev], tiling, out_path),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Forward worker exited with code {p.exitcode}")

    B, N = fx_cpu.shape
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
    return cwt, stats, wall, out_files


def _inverse_worker_blas_resident(
    device_id: int,
    worker_id: int,
    scales_cpu: torch.Tensor,         # (A,)
    trans_cpu: torch.Tensor,          # (N,)
    fwd_worker_file: str,             # forward outputs for THIS worker
    tiling: Tiling,
    out_path: str,
):
    """
    Resident inverse: load THIS worker's forward shards and compute out_partial for those scales only.
    """
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")

        scales_all = scales_cpu.to(device, non_blocking=True)
        t = trans_cpu.to(device, non_blocking=True)

        A = scales_all.numel()
        da = (scales_all[1] - scales_all[0]) if A > 1 else torch.tensor(0.0, device=device, dtype=scales_all.dtype)

        # Load forward tasks (CPU tensors)
        fwd_payload = torch.load(fwd_worker_file, map_location="cpu")
        if "error" in fwd_payload:
            raise RuntimeError(f"Forward payload contained error: {fwd_payload['error']}")

        B = int(fwd_payload["B"])
        N = int(fwd_payload["N"])

        # Time only device compute
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_evt.record()

        out_partial = torch.zeros((B, N), device=device, dtype=scales_all.dtype)

        # For each task block: upload its cwt shard once, then tile scales (block_a) and n (block_n)
        for (a0, a1, cwt_cpu_block) in fwd_payload["tasks"]:
            # cwt_cpu_block shape: (B, A_local, N)
            cwt_block_dev = cwt_cpu_block.to(device, non_blocking=True)
            A_local = a1 - a0

            # tile scales inside this shard
            for s_local0 in range(0, A_local, tiling.block_a):
                s_local1 = min(A_local, s_local0 + tiling.block_a)
                scales_blk = scales_all[a0 + s_local0 : a0 + s_local1]
                cwt_blk = cwt_block_dev[:, s_local0:s_local1, :]  # (B, Ab, N)

                out_partial += inverse_blocked_blas_partial(
                    cwt_blk, scales_blk, t, da=da, block_n=tiling.block_n
                )

        end_evt.record()
        torch.cuda.synchronize()
        gpu_s = float(start_evt.elapsed_time(end_evt)) / 1e3

        torch.save(
            {
                "worker_id": worker_id,
                "device_id": device_id,
                "gpu_time_s": gpu_s,
                "out_partial": out_partial.detach().cpu(),
            },
            out_path,
        )
    except Exception as e:
        torch.save({"worker_id": worker_id, "device_id": device_id, "error": repr(e)}, out_path)
        raise


def inverse_multi_gpu_blas_resident(
    scales: torch.Tensor,
    translations: torch.Tensor,
    gpu_ids: List[int],
    fwd_worker_files: List[str],
    tiling: Tiling,
    tmpdir: str,
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float]:
    """
    Resident inverse: one inverse worker per GPU, each reads its own forward shard file,
    computes out_partial, then host sums.
    """
    scales_cpu = scales.detach().contiguous().cpu()
    trans_cpu = translations.detach().contiguous().cpu()

    out_files: List[str] = []
    procs: List[mp.Process] = []
    stats: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    for worker_id, dev in enumerate(gpu_ids):
        out_path = os.path.join(tmpdir, f"blas_inv_worker_{worker_id}.pt")
        out_files.append(out_path)
        p = mp.Process(
            target=_inverse_worker_blas_resident,
            args=(dev, worker_id, scales_cpu, trans_cpu, fwd_worker_files[worker_id], tiling, out_path),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Inverse worker exited with code {p.exitcode}")

    # Load partials and sum
    # Need B,N from first payload
    payload0 = torch.load(out_files[0], map_location="cpu")
    if "error" in payload0:
        raise RuntimeError(f"Inverse worker failed: {payload0['error']}")
    out = payload0["out_partial"].clone()

    stats.append(
        {
            "worker_id": payload0["worker_id"],
            "device_id": payload0["device_id"],
            "gpu_time_s": payload0["gpu_time_s"],
        }
    )

    for path in out_files[1:]:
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


def append_csv(path: str, row: dict):
    fieldnames = [
        "implementation","machine","backend",
        "N","B","A","devices","tasks_per_dev","tasks_total",
        "fwd_wall_s","inv_wall_s","total_wall_s",
        "fwd_gflops","inv_gflops","total_gflops","rel_err"
    ]
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            w.writeheader()
        w.writerow(row)


def run_once(N: int, B: int, gpus: int, tasks_per_dev: int, tiling: Tiling, tmpdir: str) -> Dict[str, Any]:
    gpu_ids = select_gpus(gpus)
    D = len(gpu_ids)

    fx_1d = build_test_signal(N)
    fx = fx_1d.unsqueeze(0).repeat(B, 1)  # (B,N) on CPU

    A = N
    scales = torch.linspace(0.01, 0.10, A)
    translations = torch.linspace(-1.0, 1.0, N)

    num_tasks = max(D, tasks_per_dev * D)

    cwt, fwd_stats, fwd_wall, fwd_files = forward_multi_gpu_blas(
        fx, scales, translations, gpu_ids, num_tasks, tiling, tmpdir
    )

    out, inv_stats, inv_wall = inverse_multi_gpu_blas_resident(
        scales, translations, gpu_ids, fwd_files, tiling, tmpdir
    )

    rel_err = rel_err_l2(fx, out)

    total_wall = fwd_wall + inv_wall

    return {
        "N": N,
        "B": B,
        "A": A,
        "devices": D,
        "tasks_total": min(num_tasks, A),
        "tasks_per_dev": tasks_per_dev,
        "fwd_wall_s": fwd_wall,
        "inv_wall_s": inv_wall,
        "total_wall_s": total_wall,
        "fwd_gflops": gflops_phase(B, A, N, fwd_wall),
        "inv_gflops": gflops_phase(B, A, N, inv_wall),
        "total_gflops": gflops_total(B, A, N, total_wall),
        "rel_err": rel_err,
        "fwd_worker_stats": fwd_stats,
        "inv_worker_stats": inv_stats,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--samples", type=int, default=8192)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--gpus", type=int, default=0, help="0=all GPUs; otherwise first K GPUs")
    ap.add_argument("--tasks_per_dev", type=int, default=1, help="total tasks = max(D, tasks_per_dev*D)")
    ap.add_argument("--sweep", type=str, default="", help="comma list like 1,2,4,8 (tasks_per_dev sweep)")
    ap.add_argument("--csv", type=str, default="results.csv")
    ap.add_argument("--tmpdir", type=str, default="", help="override temp dir for worker outputs")
    ap.add_argument("--block_a", type=int, default=8, help="scales per BLAS tile")
    ap.add_argument("--block_n", type=int, default=256, help="output translations per tile")
    args = ap.parse_args()

    tiling = Tiling(block_a=max(1, args.block_a), block_n=max(1, args.block_n))

    if args.tmpdir:
        os.makedirs(args.tmpdir, exist_ok=True)
        tmpdir = args.tmpdir
    else:
        tmpdir = tempfile.mkdtemp(prefix="cwt_blas_tasks_")

    sweep = []
    if args.sweep.strip():
        sweep = [int(x) for x in args.sweep.split(",") if x.strip()]
    else:
        sweep = [args.tasks_per_dev]

    for tpd in sweep:
        r = run_once(args.samples, args.batch, args.gpus, tpd, tiling, tmpdir)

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
        append_csv(args.csv, row)

    print(f"\nAppended results CSV: {os.path.abspath(args.csv)}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
