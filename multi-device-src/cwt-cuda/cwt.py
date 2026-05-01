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
IMPLEMENTATION = os.environ.get("CWT_IMPL", "PyTorch")
MACHINE = os.environ.get("CWT_MACHINE", "UnknownMachine")
BACKEND = os.environ.get("CWT_BACKEND", "UnknownBackend")

@dataclass
class CWTConfig:
    samples: int = 4096
    batch: int = 1
    gpus: int = 0  # 0 => all
    scale_min: float = 0.01
    scale_max: float = 0.10
    t_min: float = -1.0
    t_max: float = 1.0


class CWT:
    @staticmethod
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


def gflops_matmul_like(B: int, A: int, N: int, seconds: float) -> float:
    # per phase (forward or inverse): ~2*B*A*N^2 FLOPs
    flops = 2.0 * B * A * (N * N)
    return flops / seconds / 1e9 if seconds > 0 else float("inf")


# -------------------------
# Workers (file-gather, but each worker may run multiple tasks)
# -------------------------
def _forward_worker(
    device_id: int,
    worker_id: int,
    fx_cpu: torch.Tensor,              # (B,N)
    scales_cpu: torch.Tensor,          # (A,)
    translations_cpu: torch.Tensor,    # (N,)
    tasks_for_this_gpu: List[Tuple[int, int]],
    out_path: str,
):
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")

        fx = fx_cpu.to(device, non_blocking=True)
        scales = scales_cpu.to(device, non_blocking=True)
        t = translations_cpu.to(device, non_blocking=True)

        B, N = fx.shape
        A = scales.numel()

        dt = t[1] - t[0]
        diff = t[:, None] - t[None, :]  # (N,N)

        # GPU compute timing (sum of kernels inside this worker)
        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_evt.record()

        # Collect results for each task (as CPU tensors) to avoid holding huge buffers on GPU
        task_outputs: List[Tuple[int, int, torch.Tensor]] = []

        for (a0, a1) in tasks_for_this_gpu:
            A_local = a1 - a0
            cwt_local = torch.empty((B, A_local, N), device=device, dtype=fx.dtype)

            # explicit per-scale loop (fair vs SYCL)
            for local_idx, a_val in enumerate(scales[a0:a1]):
                s = 1.0 / torch.sqrt(a_val)
                x = diff / a_val
                daughter = s * CWT.mexican_hat(x)
                cwt_local[:, local_idx, :] = fx @ daughter * dt

            task_outputs.append((a0, a1, cwt_local.detach().cpu()))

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


def forward_multi_gpu_tasks(
    fx: torch.Tensor, scales: torch.Tensor, translations: torch.Tensor,
    gpu_ids: List[int], num_tasks: int, tmpdir: str
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float]:
    """
    Returns:
      cwt_cpu (B,A,N)
      per_worker_stats [{device_id, worker_id, gpu_time_s, num_tasks}]
      wall_time_s (end-to-end spawn+compute+gather)
    """
    fx_cpu = fx.detach().contiguous().cpu()
    scales_cpu = scales.detach().contiguous().cpu()
    trans_cpu = translations.detach().contiguous().cpu()

    A = scales_cpu.numel()
    tasks = make_scale_tasks(A, num_tasks)
    assigned = assign_tasks_round_robin(tasks, gpu_ids)

    out_files = []
    procs = []
    stats: List[Dict[str, Any]] = []

    t0 = time.perf_counter()

    # Spawn one process per GPU (worker), each executes multiple tasks sequentially
    for worker_id, dev in enumerate(gpu_ids):
        out_path = os.path.join(tmpdir, f"fwd_worker_{worker_id}.pt")
        out_files.append(out_path)
        p = mp.Process(
            target=_forward_worker,
            args=(dev, worker_id, fx_cpu, scales_cpu, trans_cpu, assigned[dev], out_path),
        )
        p.start()
        procs.append(p)

    for p in procs:
        p.join()
        if p.exitcode != 0:
            raise RuntimeError(f"Forward worker exited with code {p.exitcode}")

    # Gather and assemble CWT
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
    return cwt, stats, wall


def _inverse_worker(
    device_id: int,
    worker_id: int,
    cwt_cpu: torch.Tensor,            # (B,A,N)
    scales_cpu: torch.Tensor,         # (A,)
    translations_cpu: torch.Tensor,   # (N,)
    tasks_for_this_gpu: List[Tuple[int, int]],
    out_path: str,
):
    try:
        torch.cuda.set_device(device_id)
        device = torch.device(f"cuda:{device_id}")

        cwt_all = cwt_cpu.to(device, non_blocking=True)
        scales = scales_cpu.to(device, non_blocking=True)
        b = translations_cpu.to(device, non_blocking=True)

        B, A, N = cwt_all.shape
        db = b[1] - b[0]
        da = (scales[1] - scales[0]) if A > 1 else torch.tensor(0.0, device=device, dtype=cwt_all.dtype)
        Cpsi = 2 * torch.pi / 3

        diff = b[:, None] - b[None, :]  # (N,N)

        start_evt = torch.cuda.Event(enable_timing=True)
        end_evt = torch.cuda.Event(enable_timing=True)
        torch.cuda.synchronize()
        start_evt.record()

        out_partial = torch.zeros((B, N), device=device, dtype=cwt_all.dtype)
        for (a0, a1) in tasks_for_this_gpu:
            for ai in range(a0, a1):
                aval = scales[ai]
                s = 1.0 / torch.sqrt(aval)
                x = diff / aval
                daughter = s * CWT.mexican_hat(x)
                out_partial += (cwt_all[:, ai, :] @ daughter) * db * da / (Cpsi * aval ** 2)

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


def inverse_multi_gpu_tasks(
    cwt: torch.Tensor, scales: torch.Tensor, translations: torch.Tensor,
    gpu_ids: List[int], num_tasks: int, tmpdir: str
) -> Tuple[torch.Tensor, List[Dict[str, Any]], float]:
    cwt_cpu = cwt.detach().contiguous().cpu()
    scales_cpu = scales.detach().contiguous().cpu()
    trans_cpu = translations.detach().contiguous().cpu()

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
            target=_inverse_worker,
            args=(dev, worker_id, cwt_cpu, scales_cpu, trans_cpu, assigned[dev], out_path),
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
    scales = torch.linspace(0.01, 0.10, A)
    translations = torch.linspace(-1.0, 1.0, N)

    num_tasks = max(D, tasks_per_dev * D)

    cwt, fwd_stats, fwd_wall = forward_multi_gpu_tasks(fx, scales, translations, gpu_ids, num_tasks, tmpdir)
    out, inv_stats, inv_wall = inverse_multi_gpu_tasks(cwt, scales, translations, gpu_ids, num_tasks, tmpdir)

    rel_err = (torch.norm(fx - out) / torch.norm(fx)).item()

    return {
        "N": N,
        "B": B,
        "A": A,
        "devices": D,
        "tasks_total": num_tasks,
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
        tmpdir = tempfile.mkdtemp(prefix="cwt_tasks_")

    sweep = []
    if args.sweep.strip():
        sweep = [int(x) for x in args.sweep.split(",") if x.strip()]
    else:
        sweep = [args.tasks_per_dev]

    rows = []

    fieldnames = [
        "implementation","machine","backend",
        "N","B","A","devices","tasks_per_dev","tasks_total",
        "fwd_wall_s","inv_wall_s","total_wall_s",
        "fwd_gflops","inv_gflops","total_gflops","rel_err"
    ]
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
