from __future__ import annotations

import base64
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import httpx

from vibecaptioner.json_utils import JsonExtractionError, parse_json_object
from vibecaptioner.media import MediaView
from vibecaptioner.prompts import CAPTION_SYSTEM_PROMPT, SCENE_SYSTEM_PROMPT


class BackendError(RuntimeError):
    pass


class BackendResponseError(BackendError):
    def __init__(self, message: str, raw_text: str | None = None) -> None:
        super().__init__(message)
        self.raw_text = raw_text


class VLMBackend(ABC):
    @abstractmethod
    def generate_json(
        self,
        prompt: str,
        media: MediaView | None,
        schema: dict[str, Any],
        *,
        temperature: float = 0,
    ) -> dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def generate_text(
        self,
        prompt: str,
        media: MediaView | None = None,
        *,
        temperature: float = 0.2,
    ) -> str:
        raise NotImplementedError

    @abstractmethod
    def warmup(self) -> None:
        raise NotImplementedError


class VLLMBackend(VLMBackend):
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:8001/v1",
        *,
        api_key: str = "EMPTY",
        timeout: float = 600,
        prefer_video: bool = True,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.prefer_video = prefer_video
        self.client = httpx.Client(
            base_url=self.base_url,
            timeout=timeout,
            headers={"Authorization": f"Bearer {api_key}"},
        )

    def generate_json(
        self,
        prompt: str,
        media: MediaView | None,
        schema: dict[str, Any],
        *,
        temperature: float = 0,
    ) -> dict[str, Any]:
        payload = self._chat_payload(
            prompt=prompt,
            media=media,
            system_prompt=SCENE_SYSTEM_PROMPT,
            temperature=temperature,
        )
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": schema.get("title", "StructuredResponse"),
                "schema": schema,
                "strict": True,
            },
        }
        text = self._post_chat(payload)
        try:
            return parse_json_object(text)
        except JsonExtractionError as exc:
            raise BackendResponseError(str(exc), raw_text=text) from exc

    def generate_text(
        self,
        prompt: str,
        media: MediaView | None = None,
        *,
        temperature: float = 0.2,
    ) -> str:
        payload = self._chat_payload(
            prompt=prompt,
            media=media,
            system_prompt=CAPTION_SYSTEM_PROMPT,
            temperature=temperature,
        )
        return self._post_chat(payload).strip()

    def warmup(self) -> None:
        payload = self._chat_payload(
            prompt="Respond with OK.",
            media=None,
            system_prompt="You are a health check endpoint.",
            temperature=0,
        )
        payload["max_tokens"] = 8
        self._post_chat(payload)

    def _chat_payload(
        self,
        *,
        prompt: str,
        media: MediaView | None,
        system_prompt: str,
        temperature: float,
    ) -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        if media is not None:
            content.extend(self._media_parts(media))
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": content},
            ],
            "temperature": temperature,
            "stream": False,
        }

    def _media_parts(self, media: MediaView) -> list[dict[str, Any]]:
        if self.prefer_video:
            return [
                {
                    "type": "video_url",
                    "video_url": {"url": _data_url(media.video_path, "video/mp4")},
                }
            ]
        return [
            {"type": "image_url", "image_url": {"url": _data_url(path, "image/jpeg")}}
            for path in media.frame_paths
        ]

    def _post_chat(self, payload: dict[str, Any]) -> str:
        try:
            response = self.client.post("/chat/completions", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"vLLM request failed: {exc}") from exc

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise BackendResponseError("vLLM response did not contain message content") from exc
        return _content_to_text(content)


class OllamaBackend(VLMBackend):
    def __init__(
        self,
        model: str,
        base_url: str = "http://127.0.0.1:11434",
        *,
        keep_alive: str = "30m",
        timeout: float = 600,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.keep_alive = keep_alive
        self.client = httpx.Client(base_url=self.base_url, timeout=timeout)

    def generate_json(
        self,
        prompt: str,
        media: MediaView | None,
        schema: dict[str, Any],
        *,
        temperature: float = 0,
    ) -> dict[str, Any]:
        payload = self._chat_payload(prompt, SCENE_SYSTEM_PROMPT, media, temperature)
        payload["format"] = schema
        text = self._post_chat(payload)
        try:
            return parse_json_object(text)
        except JsonExtractionError as exc:
            raise BackendResponseError(str(exc), raw_text=text) from exc

    def generate_text(
        self,
        prompt: str,
        media: MediaView | None = None,
        *,
        temperature: float = 0.2,
    ) -> str:
        payload = self._chat_payload(prompt, CAPTION_SYSTEM_PROMPT, media, temperature)
        return self._post_chat(payload).strip()

    def warmup(self) -> None:
        payload = {
            "model": self.model,
            "prompt": "",
            "stream": False,
            "keep_alive": self.keep_alive,
        }
        try:
            response = self.client.post("/api/generate", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Ollama warmup failed: {exc}") from exc

    def _chat_payload(
        self,
        prompt: str,
        system_prompt: str,
        media: MediaView | None,
        temperature: float,
    ) -> dict[str, Any]:
        user_message: dict[str, Any] = {"role": "user", "content": prompt}
        if media is not None:
            user_message["images"] = [_base64(path) for path in media.frame_paths]
        return {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                user_message,
            ],
            "stream": False,
            "keep_alive": self.keep_alive,
            "options": {"temperature": temperature},
        }

    def _post_chat(self, payload: dict[str, Any]) -> str:
        try:
            response = self.client.post("/api/chat", json=payload)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise BackendError(f"Ollama request failed: {exc}") from exc

        data = response.json()
        try:
            return data["message"]["content"]
        except (KeyError, TypeError) as exc:
            raise BackendResponseError("Ollama response did not contain message content") from exc


def make_backend(
    backend: str,
    model: str,
    base_url: str | None = None,
    *,
    timeout: float = 600,
) -> VLMBackend:
    if backend == "vllm":
        return VLLMBackend(
            model=model,
            base_url=base_url or "http://127.0.0.1:8001/v1",
            timeout=timeout,
        )
    if backend == "ollama":
        return OllamaBackend(
            model=model,
            base_url=base_url or "http://127.0.0.1:11434",
            timeout=timeout,
        )
    raise ValueError(f"unsupported backend: {backend}")


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        chunks: list[str] = []
        for part in content:
            if isinstance(part, dict):
                text = part.get("text")
                if isinstance(text, str):
                    chunks.append(text)
        return "\n".join(chunks)
    raise BackendResponseError("model response content was not text")


def _data_url(path: Path, mime_type: str) -> str:
    return f"data:{mime_type};base64,{_base64(path)}"


def _base64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode("ascii")

