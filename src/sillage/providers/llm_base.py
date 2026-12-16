"""Pluggable `LLMProvider` protocol + OpenAI-compatible & local `Qwen4-35B-A3B-FP8` reference providers."""

from __future__ import annotations

import base64
import json
import os
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests


def extract_json_block(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw LLM output (strips `<think>` traces and markdown fences)."""
    clean = re.sub(r"<think>.*?</think>", "", str(text).strip(), flags=re.DOTALL).strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", clean, flags=re.DOTALL)
    if m:
        clean = m.group(1)
    else:
        s, e = clean.find("{"), clean.rfind("}")
        if s != -1 and e != -1 and e > s:
            clean = clean[s : e + 1]
    return json.loads(clean)


def encode_image_data_url(path: str | Path) -> str:
    p = Path(path).resolve()
    b64 = base64.b64encode(p.read_bytes()).decode("ascii")
    mime = "image/png" if p.suffix.lower() == ".png" else "image/jpeg"
    return f"data:{mime};base64,{b64}"


class LLMProvider(ABC):
    """Abstract base class for pluggable text & multimodal VLM providers."""

    name: str = "llm"

    @abstractmethod
    def health_check(self) -> dict[str, Any]:
        """Return `{'ok': bool, ...}` describing endpoint reachability."""

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        """Send OpenAI-style chat messages (text or multimodal content blocks) and return text."""

    def chat_json(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        image_paths: list[str | Path] | None = None,
        temperature: float = 0.15,
        max_tokens: int = 2400,
    ) -> dict[str, Any]:
        """Convenience wrapper returning parsed JSON from text or multimodal image+text prompt."""
        if image_paths:
            content: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
            for ip in image_paths:
                content.append({"type": "image_url", "image_url": {"url": encode_image_data_url(ip)}})
            user_msg: dict[str, Any] = {"role": "user", "content": content}
        else:
            user_msg = {"role": "user", "content": user_prompt}
        raw = self.chat(
            [{"role": "system", "content": system_prompt}, user_msg],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return extract_json_block(raw)

    # Compatibility alias with legacy `Qwen4WorldClient._chat`
    def _chat(self, messages: list[dict[str, Any]], *, temperature: float = 0.2, max_tokens: int = 2048) -> str:
        return self.chat(messages, temperature=temperature, max_tokens=max_tokens)


class OpenAICompatLLMProvider(LLMProvider):
    """Any OpenAI-compatible Chat Completions endpoint (vLLM, SGLang, Ollama, OpenAI, etc.)."""

    name = "openai_compat"

    def __init__(
        self,
        api_base: str,
        model: str,
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 300.0,
        extra_body: dict[str, Any] | None = None,
    ) -> None:
        self.api_base = api_base.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = float(timeout_s)
        self.extra_body = dict(extra_body) if extra_body else {}

    def health_check(self) -> dict[str, Any]:
        try:
            r = requests.get(f"{self.api_base}/models", timeout=5.0)
            if r.ok:
                data = r.json().get("data", [])
                served = data[0]["id"] if data else self.model
                return {"ok": True, "url": self.api_base, "model": served}
            return {"ok": False, "url": self.api_base, "status_code": r.status_code}
        except requests.RequestException as exc:
            return {"ok": False, "url": self.api_base, "error": str(exc)}

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.2,
        max_tokens: int = 2048,
    ) -> str:
        hc = self.health_check()
        model_id = hc.get("model", self.model) if hc.get("ok") else self.model
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if self.extra_body:
            payload.update(self.extra_body)
        resp = requests.post(
            f"{self.api_base}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout_s,
        )
        resp.raise_for_status()
        return str(resp.json()["choices"][0]["message"]["content"])


class Qwen4Provider(OpenAICompatLLMProvider):
    """Reference local provider pre-configured for `Qwen4-35B-A3B-FP8` served via vLLM."""

    name = "qwen4"

    def __init__(
        self,
        api_base: str | None = None,
        model: str | None = None,
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 300.0,
        enable_thinking: bool = False,
    ) -> None:
        extra = None if enable_thinking else {"chat_template_kwargs": {"enable_thinking": False}}
        super().__init__(
            api_base=api_base or os.environ.get("QWEN4_API_BASE", "http://127.0.0.1:8000/v1"),
            model=model or os.environ.get("QWEN4_MODEL_NAME", "Qwen4-35B-A3B-FP8"),
            api_key=api_key,
            timeout_s=timeout_s,
            extra_body=extra,
        )


class ProviderRegistry:
    """Central registry for pluggable LLM, 3D-asset, and geometry-prior providers."""

    def __init__(self) -> None:
        self._llm: dict[str, Any] = {}
        self._asset3d: dict[str, Any] = {}
        self._geom: dict[str, Any] = {}

    def register_llm(self, name: str, provider_or_factory: Any) -> None:
        self._llm[str(name)] = provider_or_factory

    def register_asset3d(self, name: str, provider_or_factory: Any) -> None:
        self._asset3d[str(name)] = provider_or_factory

    def register_geometry_prior(self, name: str, provider_or_factory: Any) -> None:
        self._geom[str(name)] = provider_or_factory

    def get_llm(self, name: str = "qwen4", **kwargs) -> LLMProvider:
        entry = self._llm[name]
        return entry if isinstance(entry, LLMProvider) else entry(**kwargs)

    def get_asset3d(self, name: str = "hunyuan3d", **kwargs):
        from .asset3d_base import Asset3DProvider

        entry = self._asset3d[name]
        return entry if isinstance(entry, Asset3DProvider) else entry(**kwargs)

    def get_geometry_prior(self, name: str = "null", **kwargs):
        from .geometry_prior import GeometryPriorProvider

        entry = self._geom[name]
        return entry if isinstance(entry, GeometryPriorProvider) else entry(**kwargs)

    def list_providers(self) -> dict[str, list[str]]:
        return {
            "llm": sorted(self._llm),
            "asset3d": sorted(self._asset3d),
            "geometry_prior": sorted(self._geom),
        }


def default_provider_registry() -> ProviderRegistry:
    from .asset3d_base import Hunyuan3DAssetProvider
    from .geometry_prior import NullGeometryPriorProvider

    reg = ProviderRegistry()
    reg.register_llm("qwen4", Qwen4Provider)
    reg.register_llm("openai_compat", OpenAICompatLLMProvider)
    reg.register_asset3d("hunyuan3d", Hunyuan3DAssetProvider)
    reg.register_geometry_prior("null", NullGeometryPriorProvider)
    return reg
