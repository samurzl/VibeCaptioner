#!/usr/bin/env python3
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys


TORCH_VERSION = "2.7.1"
TORCHVISION_VERSION = "0.22.1"
CUDA_INDEXES = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu118": "https://download.pytorch.org/whl/cu118",
    "cpu": "https://download.pytorch.org/whl/cpu",
}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Install PyTorch and TorchVision wheels compatible with the detected NVIDIA driver."
        )
    )
    parser.add_argument(
        "--target",
        choices=sorted(CUDA_INDEXES),
        help="Override auto-detection. Useful for forcing cpu/cu126/cu128.",
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python executable/environment where torch should be installed.",
    )
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    target = args.target or detect_target()
    index_url = CUDA_INDEXES[target]
    command = build_install_command(args.python, target)
    print(f"selected PyTorch/TorchVision target: {target} ({index_url})")
    print(" ".join(command))
    if not args.dry_run:
        subprocess.run(command, check=True)


def detect_target() -> str:
    cuda_version = detect_nvidia_smi_cuda_version()
    if cuda_version is None:
        return "cpu"
    major, minor = cuda_version
    if (major, minor) >= (12, 8):
        return "cu128"
    if (major, minor) >= (12, 6):
        return "cu126"
    if (major, minor) >= (11, 8):
        return "cu118"
    return "cpu"


def build_install_command(python_executable: str, target: str) -> list[str]:
    index_url = CUDA_INDEXES[target]
    if shutil.which("uv") is not None:
        return [
            "uv",
            "pip",
            "install",
            "--python",
            python_executable,
            "--reinstall",
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
            "--index-url",
            index_url,
        ]
    return [
        python_executable,
        "-m",
        "pip",
        "install",
        "--upgrade",
        "--force-reinstall",
        f"torch=={TORCH_VERSION}",
        f"torchvision=={TORCHVISION_VERSION}",
        "--index-url",
        index_url,
    ]


def detect_nvidia_smi_cuda_version() -> tuple[int, int] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(
        ["nvidia-smi"],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


if __name__ == "__main__":
    main()
