from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from src.config import get_settings


@dataclass(slots=True)
class InferenceOutput:
    text: str
    backend: str
    model_loaded: bool


class LocalModelClient:
    """Inference client backed by remote chat-completions API.

    Class name is kept for backward compatibility with existing imports.

    mode:
    - auto: call remote API, fallback to template response if request fails.
    - local_only: strict mode, raise on remote API failure.
    - stub: always return fallback response.
    """

    def __init__(
        self,
        model_path: str | Path | None = None,
        mode: str = "auto",
        api_timeout_seconds: float | None = None,
    ) -> None:
        settings = get_settings()
        self.model_path = Path(model_path or settings.model_path)
        self.mode = mode
        self.api_base_url = str(settings.model_api_base_url).rstrip("/")
        self.api_key = (settings.model_api_key or "").strip()
        self.api_model = (settings.model_api_name or "").strip() or "gpt-4o-mini"
        resolved_timeout = (
            float(api_timeout_seconds)
            if api_timeout_seconds is not None
            else float(settings.model_api_timeout_seconds)
        )
        self.api_timeout_seconds = max(0.05, resolved_timeout)
        self._load_error = ""

    def is_model_ready(self) -> bool:
        return bool(self.api_key)

    @staticmethod
    def _fallback_response(prompt: str) -> str:
        short = re.sub(r"\s+", " ", (prompt or "").strip())
        short = short[:280] + ("..." if len(short) > 280 else "")
        return (
            "【Fallback推理】当前使用降级推理模式（远端模型调用失败）。"
            "已接收结构化Prompt并基于规则生成占位答案，请在API可用后重试。\n"
            f"Prompt摘要：{short}"
        )

    @staticmethod
    def _extract_text_from_content(content: Any) -> str:
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                    continue
                if not isinstance(item, dict):
                    continue
                if isinstance(item.get("text"), str):
                    parts.append(item["text"])
                    continue
                if item.get("type") == "output_text" and isinstance(item.get("output_text"), str):
                    parts.append(item["output_text"])
            return "\n".join(part.strip() for part in parts if part and part.strip()).strip()
        return ""

    @classmethod
    def _extract_response_text(cls, payload: dict[str, Any]) -> str:
        choices = payload.get("choices")
        if isinstance(choices, list) and choices:
            first = choices[0] if isinstance(choices[0], dict) else {}
            message = first.get("message", {}) if isinstance(first, dict) else {}
            text = cls._extract_text_from_content(message.get("content"))
            if text:
                return text

        # Compatibility fallback for some OpenAI-compatible providers.
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"].strip()
        return ""

    def _call_remote_api(
        self,
        *,
        prompt: str,
        max_length: int,
        temperature: float,
    ) -> str:
        if not self.api_key:
            raise ValueError("MODEL_API_KEY is empty.")
        if not self.api_base_url:
            raise ValueError("MODEL_API_BASE_URL is empty.")

        url = f"{self.api_base_url}/chat/completions"
        request_payload: dict[str, Any] = {
            "model": self.api_model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": max(0.0, float(temperature)),
            "max_tokens": max(1, int(max_length)),
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        with httpx.Client(timeout=self.api_timeout_seconds) as client:
            response = client.post(url, headers=headers, json=request_payload)
        response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, dict):
            raise ValueError("Unexpected API response format.")

        text = self._extract_response_text(payload)
        if not text:
            raise ValueError("Model response text is empty.")
        return text

    def generate(
        self,
        prompt: str,
        max_length: int = 1024,
        temperature: float = 0.3,
    ) -> InferenceOutput:
        if self.mode == "stub":
            return InferenceOutput(
                text=self._fallback_response(prompt),
                backend="stub",
                model_loaded=False,
            )

        try:
            text = self._call_remote_api(
                prompt=prompt,
                max_length=max_length,
                temperature=temperature,
            )
            return InferenceOutput(text=text, backend="remote_api", model_loaded=self.is_model_ready())
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            if self.mode == "local_only":
                raise
            return InferenceOutput(
                text=self._fallback_response(prompt) + f"\n降级原因：{exc}",
                backend="fallback",
                model_loaded=self.is_model_ready(),
            )

    @property
    def load_error(self) -> str:
        return self._load_error
