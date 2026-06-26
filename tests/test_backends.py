from __future__ import annotations

import json

import httpx

from vibecaptioner.backends import OllamaBackend, VLLMBackend


def test_vllm_json_request_parses_chat_response() -> None:
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": '{"score": 1}'}}]},
        )

    backend = VLLMBackend("model", base_url="http://testserver/v1")
    backend.client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://testserver/v1")
    assert backend.generate_json("prompt", None, {"title": "Score", "type": "object"}) == {"score": 1}
    assert seen_payloads[0]["response_format"]["type"] == "json_schema"


def test_ollama_json_request_uses_schema_format() -> None:
    seen_payloads = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_payloads.append(json.loads(request.content))
        return httpx.Response(200, json={"message": {"content": '{"score": 1}'}})

    backend = OllamaBackend("model", base_url="http://ollama")
    backend.client = httpx.Client(transport=httpx.MockTransport(handler), base_url="http://ollama")
    assert backend.generate_json("prompt", None, {"type": "object"}) == {"score": 1}
    assert seen_payloads[0]["format"] == {"type": "object"}
    assert seen_payloads[0]["keep_alive"] == "30m"

