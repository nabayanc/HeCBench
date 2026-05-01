#!/usr/bin/env python3
import argparse
import math
from pathlib import Path


DEVICE_COUNTS = (1, 2, 4, 6)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=".", help="multi-device-src directory")
    parser.add_argument("--benchmarks", default="kmeans hotspot3D")
    parser.add_argument("--hotspot-final-side", type=int, default=512)
    return parser.parse_args()


def generate_kmeans(root: Path):
    src = root / "data" / "kmeans" / "kdd_cup"
    out_dir = root / "data" / "weak_scaling" / "kmeans"
    out_dir.mkdir(parents=True, exist_ok=True)
    lines = src.read_text().splitlines()
    for scale in DEVICE_COUNTS:
        out = out_dir / f"kdd_cup_x{scale}"
        expected = len(lines) * scale
        if out.exists():
            with out.open() as f:
                if sum(1 for _ in f) == expected:
                    continue
        with out.open("w") as f:
            for _ in range(scale):
                for line in lines:
                    f.write(line)
                    f.write("\n")


def read_hotspot_values(path: Path):
    return path.read_text().splitlines()


def write_hotspot_file(values, base_side: int, side: int, layers: int, out: Path):
    expected = side * side * layers
    if out.exists():
        with out.open() as f:
            if sum(1 for _ in f) == expected:
                return
    with out.open("w") as f:
        for z in range(layers):
            src_z = z % layers
            for r in range(side):
                src_r = r % base_side
                row_base = src_z * base_side * base_side + src_r * base_side
                for c in range(side):
                    f.write(values[row_base + (c % base_side)])
                    f.write("\n")


def generate_hotspot(root: Path):
    base_dir = root / "data" / "hotspot3D"
    power = read_hotspot_values(base_dir / "power_512x8")
    temp = read_hotspot_values(base_dir / "temp_512x8")
    layers = 8
    out_root = root / "data" / "weak_scaling" / "hotspot3D"
    for profile, base_side in (("small", 128), ("medium", 512)):
        for devices in DEVICE_COUNTS:
            side = int(round(base_side * math.sqrt(devices)))
            out_dir = out_root / f"{profile}_g{devices}"
            out_dir.mkdir(parents=True, exist_ok=True)
            write_hotspot_file(power, 512, side, layers, out_dir / "power")
            write_hotspot_file(temp, 512, side, layers, out_dir / "temp")


def generate_hotspot_final(root: Path, base_side: int):
    base_dir = root / "data" / "hotspot3D"
    power = read_hotspot_values(base_dir / "power_512x8")
    temp = read_hotspot_values(base_dir / "temp_512x8")
    layers = 8
    out_root = root / "data" / "weak_scaling" / "hotspot3D"
    for devices in DEVICE_COUNTS:
        side = int(round(base_side * math.sqrt(devices)))
        out_dir = out_root / f"final_g{devices}"
        out_dir.mkdir(parents=True, exist_ok=True)
        write_hotspot_file(power, 512, side, layers, out_dir / "power")
        write_hotspot_file(temp, 512, side, layers, out_dir / "temp")


def main():
    args = parse_args()
    root = Path(args.root).resolve()
    benchmarks = set(args.benchmarks.split())
    if "kmeans" in benchmarks:
        generate_kmeans(root)
    if "hotspot3D" in benchmarks:
        generate_hotspot(root)
        generate_hotspot_final(root, args.hotspot_final_side)


if __name__ == "__main__":
    main()
