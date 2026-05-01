#!/usr/bin/env python3
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

TIMING_RE = re.compile(r"\[UNISYCL IRIS TIMING SUMMARY\] (.*)")
FIELD_RE = re.compile(r"([a-z0-9_]+)=([0-9.]+)")


def parse_timing(log_path: Path) -> dict[str, float]:
    try:
        text = log_path.read_text(errors="replace")
    except OSError:
        return {}
    match = TIMING_RE.search(text)
    if not match:
        return {}
    return {k: float(v) for k, v in FIELD_RE.findall(match.group(1))}


def as_float(v):
    try:
        return float(v)
    except Exception:
        return None


def fmt(v, digits=6):
    if v is None:
        return "-"
    return f"{v:.{digits}f}"


def main():
    if len(sys.argv) != 2:
        print("usage: analyze_nbody_size_ladder.py RESULTS_ROOT", file=sys.stderr)
        return 2

    root = Path(sys.argv[1])
    runtime_csvs = sorted(root.glob("nbody_*/runtime_results.csv"))
    if not runtime_csvs:
        print(f"no runtime_results.csv under {root}", file=sys.stderr)
        return 1

    rows = []
    for csv_path in runtime_csvs:
        size = csv_path.parent.name.removeprefix("nbody_")
        with csv_path.open(newline="") as f:
            for row in csv.DictReader(f):
                if row.get("benchmark") != "nbody" or row.get("status") != "pass":
                    continue
                row = dict(row)
                row["ladder_size"] = size
                rows.append(row)

    groups = defaultdict(list)
    for row in rows:
        key = (row["ladder_size"], row["compiler"], row["runtime"], row["devices"])
        groups[key].append(row)

    baselines = {}
    for key, group in groups.items():
        size, compiler, runtime, devices = key
        if devices != "1":
            continue
        baselines[(size, compiler, runtime)] = group[0]

    fields = [
        "ladder_size",
        "compiler",
        "runtime",
        "devices",
        "wall_seconds",
        "metric_value",
        "overhead_gap",
        "overhead_share",
        "throughput_speedup",
        "weak_efficiency",
        "deps_s",
        "submit_s",
        "event_wait_s",
        "barrier_wait_s",
        "inline_wait_s",
        "sync_wait_s",
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=fields)
    writer.writeheader()

    for key in sorted(groups, key=lambda k: (int(k[0]), k[1], int(k[3]))):
        size, compiler, runtime, devices = key
        row = groups[key][0]
        wall = as_float(row.get("wall_seconds"))
        metric = as_float(row.get("metric_value"))
        base = baselines.get((size, compiler, runtime))
        base_metric = as_float(base.get("metric_value")) if base else None
        weak_scale = as_float(row.get("weak_scale_factor"))
        timing = parse_timing(Path(row["log_path"]))

        out = {
            "ladder_size": size,
            "compiler": compiler,
            "runtime": runtime,
            "devices": devices,
            "wall_seconds": fmt(wall, 3),
            "metric_value": fmt(metric, 3),
            "overhead_gap": fmt((wall - metric) if wall is not None and metric is not None else None, 3),
            "overhead_share": fmt(((wall - metric) / wall) if wall not in (None, 0) and metric is not None else None, 4),
            "throughput_speedup": fmt((weak_scale * base_metric / metric) if base_metric and metric and weak_scale else None, 4),
            "weak_efficiency": fmt((base_metric / metric) if base_metric and metric else None, 4),
            "deps_s": fmt(timing.get("deps_s"), 6),
            "submit_s": fmt(timing.get("submit_s"), 6),
            "event_wait_s": fmt(timing.get("event_wait_s"), 6),
            "barrier_wait_s": fmt(timing.get("barrier_wait_s"), 6),
            "inline_wait_s": fmt(timing.get("inline_wait_s"), 6),
            "sync_wait_s": fmt(timing.get("sync_wait_s"), 6),
        }
        writer.writerow(out)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
