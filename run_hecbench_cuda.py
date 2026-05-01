#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path("/home/nabayanc/BENCHMARKS/HeCBench")
SRC_DIR = ROOT / "src"
RESULTS_DIR = ROOT / "results" / "HeCBench-cuda"
DEFAULT_NVCC = Path("/usr/bin/nvcc")
DEFAULT_ARCH = "sm_70"


@dataclass
class BenchResult:
    name: str
    path: str
    compile_status: str = "pending"
    run_status: str = "pending"
    compile_rc: int | None = None
    run_rc: int | None = None
    compile_seconds: float | None = None
    run_seconds: float | None = None
    compile_log: str | None = None
    run_log: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compile and run all HeCBench CUDA benchmarks with default settings."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--src", type=Path, default=SRC_DIR)
    parser.add_argument("--results", type=Path, default=RESULTS_DIR)
    parser.add_argument("--nvcc", type=Path, default=DEFAULT_NVCC)
    parser.add_argument("--arch", default=DEFAULT_ARCH)
    parser.add_argument("--make-jobs", type=int, default=1)
    parser.add_argument("--compile-timeout", type=int, default=1800)
    parser.add_argument("--run-timeout", type=int, default=1800)
    parser.add_argument("--bench", action="append", default=[], help="Only run selected benchmark names.")
    parser.add_argument("--skip-existing", action="store_true")
    parser.add_argument("--no-clean-results", action="store_true")
    return parser.parse_args()


def discover_benchmarks(src_dir: Path) -> list[Path]:
    benches = []
    for path in sorted(src_dir.glob("*-cuda")):
        if path.is_dir() and (path / "Makefile").exists():
            benches.append(path)
    return benches


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def format_seconds(seconds: float) -> str:
    minutes, sec = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours:d}:{minutes:02d}:{sec:02d}"
    return f"{minutes:02d}:{sec:02d}"


def print_progress(stage: str, index: int, total: int, name: str, start: float) -> None:
    elapsed = format_seconds(time.time() - start)
    print(f"[{stage} {index}/{total}] {name}  elapsed={elapsed}", flush=True)


def run_command(
    cmd: list[str],
    cwd: Path,
    env: dict[str, str],
    timeout: int,
    log_path: Path,
) -> tuple[str, int | None, float]:
    started = time.time()
    with log_path.open("w", encoding="utf-8") as log:
        log.write(f"$ {' '.join(cmd)}\n")
        log.write(f"cwd={cwd}\n\n")
        log.flush()
        try:
            completed = subprocess.run(
                cmd,
                cwd=cwd,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=timeout,
                text=True,
                check=False,
            )
            elapsed = time.time() - started
            status = "ok" if completed.returncode == 0 else "failed"
            log.write(f"\n[{status}] returncode={completed.returncode} elapsed={elapsed:.3f}s\n")
            return status, completed.returncode, elapsed
        except subprocess.TimeoutExpired:
            elapsed = time.time() - started
            log.write(f"\n[timed_out] elapsed={elapsed:.3f}s timeout={timeout}s\n")
            return "timed_out", None, elapsed


def should_skip(result_dir: Path, skip_existing: bool) -> bool:
    if not skip_existing:
        return False
    compile_log = result_dir / "compile.log"
    run_log = result_dir / "run.log"
    return compile_log.exists() and run_log.exists()


def summarize(results: Iterable[BenchResult]) -> dict[str, int]:
    out = {
        "compile_ok": 0,
        "compile_failed": 0,
        "compile_timed_out": 0,
        "run_ok": 0,
        "run_failed": 0,
        "run_timed_out": 0,
        "run_skipped": 0,
    }
    for item in results:
        if item.compile_status == "ok":
            out["compile_ok"] += 1
        elif item.compile_status == "timed_out":
            out["compile_timed_out"] += 1
        elif item.compile_status not in {"pending", "skipped"}:
            out["compile_failed"] += 1

        if item.run_status == "ok":
            out["run_ok"] += 1
        elif item.run_status == "timed_out":
            out["run_timed_out"] += 1
        elif item.run_status == "skipped":
            out["run_skipped"] += 1
        elif item.run_status not in {"pending"}:
            out["run_failed"] += 1
    return out


def main() -> int:
    args = parse_args()

    if not args.nvcc.exists():
        print(f"error: nvcc not found at {args.nvcc}", file=sys.stderr)
        return 2

    benches = discover_benchmarks(args.src)
    if args.bench:
        wanted = set(args.bench)
        benches = [bench for bench in benches if bench.name in wanted]

    if not benches:
        print("error: no CUDA benchmarks found", file=sys.stderr)
        return 2

    results_dir = args.results
    if results_dir.exists() and not args.no_clean_results and not args.skip_existing:
        shutil.rmtree(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["PATH"] = f"{args.nvcc.parent}:{env.get('PATH', '')}"

    metadata = {
        "root": str(args.root),
        "src": str(args.src),
        "results": str(results_dir),
        "nvcc": str(args.nvcc),
        "arch": args.arch,
        "make_jobs": args.make_jobs,
        "compile_timeout": args.compile_timeout,
        "run_timeout": args.run_timeout,
        "benchmarks": [bench.name for bench in benches],
        "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    write_text(results_dir / "metadata.json", json.dumps(metadata, indent=2) + "\n")

    results: list[BenchResult] = []
    overall_start = time.time()

    print(f"Discovered {len(benches)} CUDA benchmarks", flush=True)
    print(f"Results will be stored in {results_dir}", flush=True)

    for idx, bench in enumerate(benches, start=1):
        result = BenchResult(name=bench.name, path=str(bench))
        bench_result_dir = results_dir / bench.name
        bench_result_dir.mkdir(parents=True, exist_ok=True)

        if should_skip(bench_result_dir, args.skip_existing):
            result.compile_status = "skipped"
            result.run_status = "skipped"
            results.append(result)
            print(f"[skip {idx}/{len(benches)}] {bench.name}", flush=True)
            continue

        print_progress("compile", idx, len(benches), bench.name, overall_start)
        compile_log = bench_result_dir / "compile.log"
        compile_cmd = [
            "make",
            "clean",
        ]
        run_command(compile_cmd, bench, env, args.compile_timeout, bench_result_dir / "clean.log")

        compile_cmd = [
            "make",
            f"-j{args.make_jobs}",
            f"ARCH={args.arch}",
            f"NVCC={args.nvcc}",
        ]
        c_status, c_rc, c_secs = run_command(
            compile_cmd, bench, env, args.compile_timeout, compile_log
        )
        result.compile_status = c_status
        result.compile_rc = c_rc
        result.compile_seconds = c_secs
        result.compile_log = str(compile_log)

        if c_status != "ok":
            result.run_status = "skipped"
            results.append(result)
            continue

        print_progress("run", idx, len(benches), bench.name, overall_start)
        run_log = bench_result_dir / "run.log"
        run_cmd = [
            "make",
            "run",
            f"ARCH={args.arch}",
            f"NVCC={args.nvcc}",
        ]
        r_status, r_rc, r_secs = run_command(run_cmd, bench, env, args.run_timeout, run_log)
        result.run_status = r_status
        result.run_rc = r_rc
        result.run_seconds = r_secs
        result.run_log = str(run_log)
        results.append(result)

    summary = {
        "started_at": metadata["started_at"],
        "finished_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": time.time() - overall_start,
        "counts": summarize(results),
        "results": [asdict(item) for item in results],
    }
    write_text(results_dir / "summary.json", json.dumps(summary, indent=2) + "\n")

    lines = [
        "name\tcompile_status\trun_status\tcompile_rc\trun_rc\tcompile_seconds\trun_seconds\tpath"
    ]
    for item in results:
        lines.append(
            "\t".join(
                [
                    item.name,
                    item.compile_status,
                    item.run_status,
                    "" if item.compile_rc is None else str(item.compile_rc),
                    "" if item.run_rc is None else str(item.run_rc),
                    "" if item.compile_seconds is None else f"{item.compile_seconds:.3f}",
                    "" if item.run_seconds is None else f"{item.run_seconds:.3f}",
                    item.path,
                ]
            )
        )
    write_text(results_dir / "summary.tsv", "\n".join(lines) + "\n")

    counts = summary["counts"]
    print("\nSummary", flush=True)
    for key, value in counts.items():
        print(f"- {key}: {value}", flush=True)
    print(f"- summary: {results_dir / 'summary.json'}", flush=True)
    print(f"- logs: {results_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
