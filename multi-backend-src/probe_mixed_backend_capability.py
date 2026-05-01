#!/usr/bin/env python3
"""Probe whether the Zenith toolchains can support mixed CUDA+HIP experiments."""

from __future__ import annotations

import argparse
import csv
import os
import shutil
import subprocess
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def which(name: str) -> str:
    return shutil.which(name) or ""


def run_probe(name: str, cmd: list[str], out_dir: Path, timeout: int = 60) -> dict[str, str]:
    stdout = out_dir / f"{name}.stdout.log"
    stderr = out_dir / f"{name}.stderr.log"
    started = time.perf_counter()
    status = "pass"
    try:
        with stdout.open("w") as out, stderr.open("w") as err:
            rc = subprocess.run(cmd, stdout=out, stderr=err, timeout=timeout).returncode
        if rc != 0:
            status = "fail"
    except (OSError, subprocess.TimeoutExpired):
        status = "fail"
    return {
        "probe": name,
        "status": status,
        "elapsed_s": f"{time.perf_counter() - started:.6f}",
        "command": " ".join(cmd),
        "stdout_log": str(stdout),
        "stderr_log": str(stderr),
    }

PROBE_SOURCE = r'''
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>
#include <vector>

static std::string lower(std::string v) {
  std::transform(v.begin(), v.end(), v.begin(), [](unsigned char c) { return std::tolower(c); });
  return v;
}

int main() {
  std::vector<sycl::device> devices = sycl::device::get_devices();
  sycl::device cuda_dev;
  sycl::device amd_dev;
  bool have_cuda = false;
  bool have_amd = false;
  for (const auto &dev : devices) {
    std::string name = lower(dev.get_info<sycl::info::device::name>());
    std::string vendor = lower(dev.get_info<sycl::info::device::vendor>());
    std::string platform = lower(dev.get_platform().get_info<sycl::info::platform::name>());
    std::string haystack = name + " " + vendor + " " + platform;
    if (!have_cuda && (haystack.find("nvidia") != std::string::npos || haystack.find("cuda") != std::string::npos)) {
      cuda_dev = dev;
      have_cuda = true;
    }
    if (!have_amd && (haystack.find("amd") != std::string::npos || haystack.find("hip") != std::string::npos || haystack.find("rocm") != std::string::npos)) {
      amd_dev = dev;
      have_amd = true;
    }
  }
  if (!have_cuda || !have_amd) {
    std::cerr << "missing devices cuda=" << have_cuda << " amd=" << have_amd << "\n";
    return 2;
  }
  int cuda_value = 0;
  int amd_value = 0;
  {
    sycl::queue q(cuda_dev);
    sycl::buffer<int, 1> b(&cuda_value, sycl::range<1>(1));
    q.submit([&](sycl::handler &h) {
      auto a = b.get_access<sycl::access::mode::write>(h);
      h.single_task([=]() { a[0] = 17; });
    }).wait();
  }
  {
    sycl::queue q(amd_dev);
    sycl::buffer<int, 1> b(&amd_value, sycl::range<1>(1));
    q.submit([&](sycl::handler &h) {
      auto a = b.get_access<sycl::access::mode::write>(h);
      h.single_task([=]() { a[0] = 23; });
    }).wait();
  }
  std::cout << "cuda_value=" << cuda_value << " amd_value=" << amd_value << "\n";
  std::cout << "cuda_device=" << cuda_dev.get_info<sycl::info::device::name>() << "\n";
  std::cout << "amd_device=" << amd_dev.get_info<sycl::info::device::name>() << "\n";
  return (cuda_value == 17 && amd_value == 23) ? 0 : 3;
}
'''


def write_probe_source(out_dir: Path) -> Path:
    source = out_dir / "mixed_sycl_probe.cpp"
    source.write_text(PROBE_SOURCE)
    return source


def run_compile_and_execute_probe(
    name: str,
    compile_cmds: list[list[str]],
    exe: Path,
    out_dir: Path,
    timeout: int = 180,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    compile_pass = False
    for index, cmd in enumerate(compile_cmds):
        row = run_probe(f"{name}_compile_{index}", cmd, out_dir, timeout=timeout)
        rows.append(row)
        if row["status"] == "pass":
            compile_pass = True
            break
    if compile_pass:
        rows.append(run_probe(f"{name}_run", [str(exe)], out_dir, timeout=timeout))
    else:
        rows.append(
            {
                "probe": f"{name}_run",
                "status": "unsupported",
                "elapsed_s": "0.000000",
                "command": str(exe),
                "stdout_log": "",
                "stderr_log": "",
            }
        )
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-root", type=Path, default=ROOT / "results")
    parser.add_argument("--run-id", default=time.strftime("%Y%m%d_%H%M%S_capability"))
    args = parser.parse_args()

    out_dir = args.results_root / args.run_id
    out_dir.mkdir(parents=True, exist_ok=True)

    dpcpp = os.environ.get("DPCPP_CXX") or which("icpx") or which("clang++")
    acpp = os.environ.get("ADAPTIVECPP_CXX") or which("acpp")
    nvcc = os.environ.get("NVCC_BIN") or which("nvcc")
    hipcc = os.environ.get("HIPCC_BIN") or which("hipcc")

    rows: list[dict[str, str]] = [
        {"probe": "nvcc_found", "status": "pass" if nvcc else "fail", "elapsed_s": "0.000000", "command": nvcc, "stdout_log": "", "stderr_log": ""},
        {"probe": "hipcc_found", "status": "pass" if hipcc else "fail", "elapsed_s": "0.000000", "command": hipcc, "stdout_log": "", "stderr_log": ""},
        {"probe": "dpcpp_found", "status": "pass" if dpcpp else "fail", "elapsed_s": "0.000000", "command": dpcpp, "stdout_log": "", "stderr_log": ""},
        {"probe": "adaptivecpp_found", "status": "pass" if acpp else "fail", "elapsed_s": "0.000000", "command": acpp, "stdout_log": "", "stderr_log": ""},
    ]
    if dpcpp:
        rows.append(run_probe("dpcpp_version", [dpcpp, "--version"], out_dir))
        rows.append(run_probe("dpcpp_targets_help", [dpcpp, "--help"], out_dir))
    if acpp:
        rows.append(run_probe("adaptivecpp_version", [acpp, "--version"], out_dir))
        rows.append(run_probe("adaptivecpp_targets_help", [acpp, "--help"], out_dir))
    if nvcc:
        rows.append(run_probe("nvcc_version", [nvcc, "--version"], out_dir))
    if hipcc:
        rows.append(run_probe("hipcc_version", [hipcc, "--version"], out_dir))

    source = write_probe_source(out_dir)
    cuda_arch = os.environ.get("CUDA_DEV_TARGET", "sm_86")
    hip_arch = os.environ.get("HIP_DEV_TARGET", "gfx1030")
    if dpcpp:
        exe = out_dir / "dpcpp_mixed_sycl_probe"
        rows.extend(
            run_compile_and_execute_probe(
                "dpcpp_mixed_cuda_amd",
                [
                    [
                        dpcpp,
                        "-std=c++17",
                        "-fsycl",
                        f"-fsycl-targets=nvptx64-nvidia-cuda,amdgcn-amd-amdhsa",
                        "-Xsycl-target-backend=nvptx64-nvidia-cuda",
                        f"--cuda-gpu-arch={cuda_arch}",
                        "-Xsycl-target-backend=amdgcn-amd-amdhsa",
                        f"--offload-arch={hip_arch}",
                        str(source),
                        "-o",
                        str(exe),
                    ],
                    [
                        dpcpp,
                        "-std=c++17",
                        "-fsycl",
                        f"-fsycl-targets=nvptx64-nvidia-cuda",
                        "-Xsycl-target-backend",
                        f"--cuda-gpu-arch={cuda_arch}",
                        str(source),
                        "-o",
                        str(exe),
                    ],
                ],
                exe,
                out_dir,
            )
        )
    if acpp:
        exe = out_dir / "adaptivecpp_mixed_sycl_probe"
        rows.extend(
            run_compile_and_execute_probe(
                "adaptivecpp_mixed_cuda_amd",
                [
                    [
                        acpp,
                        "--acpp-targets=cuda:%s,hip:%s" % (cuda_arch, hip_arch),
                        "-std=c++17",
                        str(source),
                        "-o",
                        str(exe),
                    ],
                    [
                        acpp,
                        "--acpp-targets=generic",
                        "-std=c++17",
                        str(source),
                        "-o",
                        str(exe),
                    ],
                ],
                exe,
                out_dir,
            )
        )

    out_csv = out_dir / "mixed_backend_capability.csv"
    with out_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    latest = args.results_root / "latest-capability"
    if latest.exists() or latest.is_symlink():
        latest.unlink()
    latest.symlink_to(out_dir.name)
    return 0 if all(row["status"] == "pass" for row in rows if row["probe"].endswith("_found")) else 1


if __name__ == "__main__":
    raise SystemExit(main())
