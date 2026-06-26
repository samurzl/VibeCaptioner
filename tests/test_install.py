from __future__ import annotations

import importlib.util
import platform
import sys
from pathlib import Path


def load_install_module():
    path = Path(__file__).parents[1] / "install.py"
    spec = importlib.util.spec_from_file_location("install", path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_extras_for_profile() -> None:
    module = load_install_module()

    assert module.extras_for_profile("core") == []
    assert module.extras_for_profile("full") == ["collector"]
    assert module.extras_for_profile("dev") == ["collector", "dev"]
    assert module.editable_target_for_profile("dev") == ".[collector,dev]"


def test_torch_target_auto_skips_macos(monkeypatch) -> None:
    module = load_install_module()

    monkeypatch.setattr(module.platform, "system", lambda: "Darwin")
    assert module.select_torch_target("auto") == "skip"


def test_torch_target_auto_uses_nvidia_smi_on_linux(monkeypatch) -> None:
    module = load_install_module()

    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: (12, 8))
    assert module.select_torch_target("auto") == "cu128"

    monkeypatch.setattr(module, "detect_nvidia_smi_cuda_version", lambda: None)
    assert module.select_torch_target("auto") == "cpu"


def test_missing_ffmpeg_message_is_os_specific(monkeypatch) -> None:
    module = load_install_module()

    monkeypatch.setattr(module.platform, "system", lambda: "Windows")
    assert "winget" in module.missing_ffmpeg_message()

    monkeypatch.setattr(module.platform, "system", lambda: "Linux")
    assert "apt-get" in module.missing_ffmpeg_message()


def test_activation_hint() -> None:
    module = load_install_module()
    hint = module.activation_hint(Path(".venv"))
    if platform.system() == "Windows":
        assert "Scripts" in hint
    else:
        assert hint.startswith("source ")


def test_uv_environment_sets_link_mode() -> None:
    module = load_install_module()
    context = module.InstallContext(
        repo_root=Path("."),
        venv_path=Path(".venv"),
        python="python",
        use_uv=True,
        uv_link_mode="copy",
        dry_run=True,
        verbose=False,
    )
    assert module.uv_environment(context)["UV_LINK_MODE"] == "copy"
