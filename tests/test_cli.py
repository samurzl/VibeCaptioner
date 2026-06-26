from __future__ import annotations

import argparse

import pytest

from vibecaptioner import cli


def test_serve_vllm_reports_missing_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: None)

    args = argparse.Namespace(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        host="127.0.0.1",
        port=8001,
        trust_remote_code=False,
        extra_arg=[],
    )

    with pytest.raises(RuntimeError, match="uv sync --extra vllm"):
        cli.run_serve_vllm(args)


def test_serve_vllm_invokes_openai_api_server(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(cli.importlib.util, "find_spec", lambda name: object())
    monkeypatch.setattr(cli.subprocess, "run", lambda command, check: calls.append((command, check)))

    args = argparse.Namespace(
        model="Qwen/Qwen2.5-VL-7B-Instruct",
        host="0.0.0.0",
        port=8001,
        trust_remote_code=True,
        extra_arg=["--dtype", "half"],
    )

    cli.run_serve_vllm(args)

    command, check = calls[0]
    assert check is True
    assert command[1:4] == ["-m", "vllm.entrypoints.openai.api_server", "--model"]
    assert "--trust-remote-code" in command
    assert command[-2:] == ["--dtype", "half"]
