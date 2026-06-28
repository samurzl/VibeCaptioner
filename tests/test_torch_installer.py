from __future__ import annotations

import importlib.util
from pathlib import Path


def load_installer_module():
    path = Path(__file__).parents[1] / "scripts" / "install_torch_for_driver.py"
    spec = importlib.util.spec_from_file_location("install_torch_for_driver", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_detect_target_maps_driver_cuda_to_pytorch_wheel(monkeypatch) -> None:
    module = load_installer_module()

    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: (12, 8))
    assert module.detect_target() == "cu128"

    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: (12, 6))
    assert module.detect_target() == "cu126"

    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: (12, 1))
    assert module.detect_target() == "cu118"

    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: None)
    assert module.detect_target() == "cpu"


def test_build_install_command_prefers_uv_when_available(monkeypatch) -> None:
    module = load_installer_module()

    monkeypatch.setattr(module.shutil, "which", lambda name: "/usr/bin/uv" if name == "uv" else None)
    command = module.build_install_command("/venv/bin/python", "cu126")
    assert command[:5] == ["uv", "pip", "install", "--python", "/venv/bin/python"]
    assert "torch==2.7.1" in command
    assert "torchvision==0.22.1" in command
    assert command[-1].endswith("/cu126")
