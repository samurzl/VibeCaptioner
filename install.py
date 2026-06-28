#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import platform
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent
MIN_PYTHON = (3, 11)
TORCH_VERSION = "2.7.1"
TORCHVISION_VERSION = "0.22.1"
TORCH_INDEXES = {
    "cpu": "https://download.pytorch.org/whl/cpu",
    "cu118": "https://download.pytorch.org/whl/cu118",
    "cu126": "https://download.pytorch.org/whl/cu126",
    "cu128": "https://download.pytorch.org/whl/cu128",
}


class InstallError(RuntimeError):
    pass


@dataclass
class CommandResult:
    command: list[str]
    returncode: int
    stdout: str = ""
    stderr: str = ""


@dataclass
class InstallContext:
    repo_root: Path
    venv_path: Path
    python: str
    use_uv: bool
    uv_link_mode: str | None
    dry_run: bool
    verbose: bool
    warnings: list[str] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)

    @property
    def venv_python(self) -> Path:
        if platform.system() == "Windows":
            return self.venv_path / "Scripts" / "python.exe"
        return self.venv_path / "bin" / "python"


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    try:
        context = build_context(args)
        run_install(args, context)
    except InstallError as exc:
        print(f"\nInstallation could not continue:\n{exc}", file=sys.stderr)
        raise SystemExit(2) from exc
    except subprocess.CalledProcessError as exc:
        command = " ".join(str(part) for part in exc.cmd)
        print(f"\nCommand failed with exit code {exc.returncode}:\n{command}", file=sys.stderr)
        raise SystemExit(exc.returncode) from exc


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Install VibeCaptioner into a local virtual environment and diagnose common "
            "OS, ffmpeg, and PyTorch/CUDA issues."
        )
    )
    parser.add_argument(
        "--profile",
        choices=["core", "full", "dev"],
        default="full",
        help="core installs captioning only; full adds collector deps; dev also adds pytest.",
    )
    parser.add_argument("--venv", type=Path, default=Path(".venv"))
    parser.add_argument("--python", default=sys.executable, help="Python used to create/sync the env.")
    parser.add_argument("--no-uv", action="store_true", help="Use venv+pip even if uv is installed.")
    parser.add_argument(
        "--uv-link-mode",
        choices=["clone", "copy", "hardlink", "symlink"],
        help="Set UV_LINK_MODE for uv installs. Use copy on network volumes such as RunPod.",
    )
    parser.add_argument(
        "--torch",
        choices=["auto", "skip", "cpu", "cu118", "cu126", "cu128"],
        default="auto",
        help="Torch wheel override for collector installs. auto uses nvidia-smi where useful.",
    )
    parser.add_argument("--skip-ffmpeg-check", action="store_true")
    parser.add_argument("--run-tests", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser


def build_context(args: argparse.Namespace) -> InstallContext:
    repo_root = REPO_ROOT
    if not (repo_root / "pyproject.toml").exists():
        raise InstallError(f"install.py must be run from the repository checkout, got {repo_root}")

    check_python_version(sys.version_info[:3])
    target_version = detect_python_version(args.python)
    check_python_version(target_version)
    use_uv = shutil.which("uv") is not None and not args.no_uv
    venv_path = args.venv if args.venv.is_absolute() else repo_root / args.venv
    return InstallContext(
        repo_root=repo_root,
        venv_path=venv_path,
        python=args.python,
        use_uv=use_uv,
        uv_link_mode=args.uv_link_mode,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )


def run_install(args: argparse.Namespace, context: InstallContext) -> None:
    print_environment_summary(context)
    if not context.use_uv:
        ensure_venv(context)

    install_project(args.profile, context)

    torch_target = select_torch_target(args.torch)
    if args.profile != "core" and torch_target != "skip":
        install_torch(torch_target, context)
    elif args.profile == "core":
        context.warnings.append("Skipped Torch setup because --profile core does not install collector deps.")

    run_readiness_checks(args, context)
    print_summary(context)


def check_python_version(version: tuple[int, int, int]) -> None:
    if version < (*MIN_PYTHON, 0):
        raise InstallError(
            f"Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]}+ is required. "
            f"This interpreter is {version[0]}.{version[1]}.{version[2]}."
        )


def detect_python_version(python: str) -> tuple[int, int, int]:
    result = subprocess.run(
        [
            python,
            "-c",
            "import sys; print('.'.join(str(part) for part in sys.version_info[:3]))",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise InstallError(f"Could not run target Python {python!r}: {result.stderr.strip()}")
    version = result.stdout.strip()
    try:
        major, minor, patch = version.split(".", 2)
        return int(major), int(minor), int(patch)
    except ValueError as exc:
        raise InstallError(f"Could not parse target Python version from {python!r}: {version}") from exc


def ensure_venv(context: InstallContext) -> None:
    if context.venv_python.exists():
        return
    run_command([context.python, "-m", "venv", str(context.venv_path)], context)
    run_command([str(context.venv_python), "-m", "pip", "install", "--upgrade", "pip"], context)


def install_project(profile: str, context: InstallContext) -> None:
    if context.use_uv:
        command = ["uv", "sync"]
        for extra in extras_for_profile(profile):
            command.extend(["--extra", extra])
        command.extend(["--python", context.python])
        env = uv_environment(context)
        if context.venv_path != context.repo_root / ".venv":
            env["UV_PROJECT_ENVIRONMENT"] = str(context.venv_path)
        run_command(command, context, env=env)
        return

    target = editable_target_for_profile(profile)
    run_command([str(context.venv_python), "-m", "pip", "install", "-e", target], context)


def extras_for_profile(profile: str) -> list[str]:
    if profile == "core":
        return []
    if profile == "full":
        return ["collector"]
    if profile == "dev":
        return ["collector", "dev"]
    raise ValueError(profile)


def editable_target_for_profile(profile: str) -> str:
    extras = extras_for_profile(profile)
    if not extras:
        return "."
    return f".[{','.join(extras)}]"


def select_torch_target(requested: str) -> str:
    if requested != "auto":
        return requested
    if platform.system() == "Darwin":
        return "skip"
    return detect_torch_target_from_nvidia_smi()


def detect_torch_target_from_nvidia_smi() -> str:
    cuda_version = detect_nvidia_smi_cuda_version()
    if cuda_version is None:
        return "cpu"
    if cuda_version >= (12, 8):
        return "cu128"
    if cuda_version >= (12, 6):
        return "cu126"
    if cuda_version >= (11, 8):
        return "cu118"
    return "cpu"


def detect_nvidia_smi_cuda_version() -> tuple[int, int] | None:
    if shutil.which("nvidia-smi") is None:
        return None
    result = subprocess.run(["nvidia-smi"], check=False, capture_output=True, text=True)
    if result.returncode != 0:
        return None
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", result.stdout)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2))


def install_torch(target: str, context: InstallContext) -> None:
    if target not in TORCH_INDEXES:
        raise InstallError(f"Unsupported Torch target: {target}")
    if platform.system() == "Darwin" and target.startswith("cu"):
        raise InstallError(
            "CUDA Torch wheels are not available for macOS. Use --torch auto or --torch skip."
        )
    python = context.venv_python if context.venv_python.exists() else Path(context.python)
    index_url = TORCH_INDEXES[target]
    if context.use_uv:
        command = [
            "uv",
            "pip",
            "install",
            "--python",
            str(python),
            "--reinstall",
            f"torch=={TORCH_VERSION}",
            f"torchvision=={TORCHVISION_VERSION}",
            "--index-url",
            index_url,
        ]
    else:
        command = [
            str(python),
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
    print(f"Installing Torch/TorchVision target {target} from {index_url}")
    run_command(command, context, env=uv_environment(context) if context.use_uv else None)


def uv_environment(context: InstallContext) -> dict[str, str]:
    env = os.environ.copy()
    if context.uv_link_mode:
        env["UV_LINK_MODE"] = context.uv_link_mode
    return env


def run_readiness_checks(args: argparse.Namespace, context: InstallContext) -> None:
    if not args.skip_ffmpeg_check:
        for executable in ("ffmpeg", "ffprobe"):
            if shutil.which(executable) is None:
                context.blockers.append(missing_ffmpeg_message())
                break

    python = context.venv_python if context.venv_python.exists() else Path(context.python)
    run_python_check(python, "import vibecaptioner; print('vibecaptioner import OK')", context)
    run_python_check(python, "import httpx, pydantic; print('core dependencies OK')", context)

    if args.profile != "core":
        run_python_check(
            python,
            (
                "import scenedetect, cv2, transnetv2_pytorch, torch, torchvision; "
                "print('collector dependencies OK; torch=' + torch.__version__ "
                "+ '; torchvision=' + torchvision.__version__)"
            ),
            context,
        )

    if args.run_tests:
        run_command([str(python), "-m", "pytest"], context)


def run_python_check(python: Path, code: str, context: InstallContext) -> None:
    run_command([str(python), "-c", code], context)


def run_command(
    command: list[str],
    context: InstallContext,
    *,
    env: dict[str, str] | None = None,
) -> CommandResult:
    display = " ".join(str(part) for part in command)
    print(f"$ {display}")
    if context.dry_run:
        return CommandResult(command=command, returncode=0)

    result = subprocess.run(
        command,
        cwd=context.repo_root,
        env=env,
        capture_output=not context.verbose,
        text=True,
        check=False,
    )
    if context.verbose:
        stdout = ""
        stderr = ""
    else:
        stdout = result.stdout or ""
        stderr = result.stderr or ""
        if stdout.strip():
            print(stdout.rstrip())
        if stderr.strip():
            print(stderr.rstrip(), file=sys.stderr)
    if result.returncode != 0:
        raise subprocess.CalledProcessError(
            result.returncode,
            command,
            output=stdout,
            stderr=stderr,
        )
    return CommandResult(command=command, returncode=result.returncode, stdout=stdout, stderr=stderr)


def print_environment_summary(context: InstallContext) -> None:
    print("VibeCaptioner installer")
    print(f"repo: {context.repo_root}")
    print(f"os: {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"python: {sys.version.split()[0]} at {sys.executable}")
    print(f"env: {context.venv_path}")
    print(f"installer: {'uv' if context.use_uv else 'venv+pip'}")
    if context.use_uv and context.uv_link_mode:
        print(f"uv link mode: {context.uv_link_mode}")
    cuda_version = detect_nvidia_smi_cuda_version()
    if cuda_version:
        print(f"nvidia-smi CUDA API: {cuda_version[0]}.{cuda_version[1]}")
    else:
        print("nvidia-smi CUDA API: not detected")


def print_summary(context: InstallContext) -> None:
    if context.warnings:
        print("\nWarnings:")
        for warning in context.warnings:
            print(f"- {warning}")

    if context.blockers:
        print("\nInstallation finished, but the repo is not fully ready:")
        for blocker in dict.fromkeys(context.blockers):
            print(f"- {blocker}")
        raise InstallError("Resolve the blocker(s) above and rerun install.py.")

    activation = activation_hint(context.venv_path)
    print("\nInstallation complete.")
    print(f"Activate the environment with: {activation}")
    print("Try: vibecaptioner --help")


def activation_hint(venv_path: Path) -> str:
    if platform.system() == "Windows":
        return str(venv_path / "Scripts" / "activate")
    return f"source {venv_path / 'bin' / 'activate'}"


def missing_ffmpeg_message() -> str:
    system = platform.system()
    if system == "Darwin":
        return "ffmpeg/ffprobe not found. Install with: brew install ffmpeg"
    if system == "Windows":
        return "ffmpeg/ffprobe not found. Install with: winget install Gyan.FFmpeg"
    if system == "Linux":
        return (
            "ffmpeg/ffprobe not found. Install with your package manager, e.g. "
            "sudo apt-get install ffmpeg, sudo dnf install ffmpeg, or sudo pacman -S ffmpeg"
        )
    return "ffmpeg/ffprobe not found. Install FFmpeg and ensure ffmpeg and ffprobe are on PATH."


if __name__ == "__main__":
    main()
