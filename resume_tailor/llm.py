"""Local Ollama client. Only ever talks to the configured local base_url.

`think: false` + low temperature + JSON-schema `format`, streamed so slow CPU runs show progress,
cached per exact request so reruns and resumed runs cost nothing.
"""

from __future__ import annotations

import json
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .cache import JsonCache, key_of
from .config import LLMConfig


class LLMError(RuntimeError):
    pass


class LLM(Protocol):
    """What the pipeline needs from a model. Tests substitute a fake."""

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]: ...


@dataclass
class CallStats:
    label: str
    cached: bool
    seconds: float
    tokens: int


Progress = Callable[[str, int], None]
_THINK = re.compile(r"<think>.*?</think>", re.S)


def stderr_progress(label: str, tokens: int) -> None:
    sys.stderr.write(f"\r  {label}: {tokens} tokens")
    sys.stderr.flush()


def parse_json_object(content: str) -> dict[str, Any]:
    """Pure: the model's text -> a JSON object, tolerating <think> blocks and code fences."""
    text = _THINK.sub("", content).strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        data = json.loads(text)
    except ValueError as e:
        raise LLMError(f"model did not return valid JSON: {e}") from e
    if not isinstance(data, dict):
        raise LLMError("model returned JSON that is not an object")
    return data


class OllamaLLM:
    def __init__(
        self,
        cfg: LLMConfig,
        client: httpx.Client,
        cache: JsonCache | None = None,
        progress: Progress | None = None,
    ) -> None:
        self.cfg = cfg
        self.client = client
        self.cache = cache
        self.progress = progress
        self.stats: list[CallStats] = []

    def _request(self, system: str, user: str, schema: dict[str, Any]) -> dict[str, Any]:
        return {
            "model": self.cfg.model,
            "stream": True,
            "think": False,
            "format": schema,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": self.cfg.temperature, "num_ctx": self.cfg.num_ctx},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }

    def _generate(self, body: dict[str, Any], label: str) -> tuple[str, int]:
        url = f"{self.cfg.base_url}/api/chat"
        parts: list[str] = []
        tokens = 0
        try:
            with self.client.stream("POST", url, json=body, timeout=self.cfg.timeout_seconds) as r:
                if r.status_code == 404:
                    raise LLMError(
                        f"model {self.cfg.model!r} not found; run `ollama pull {self.cfg.model}`"
                    )
                if r.status_code != 200:
                    r.read()
                    raise LLMError(f"ollama returned HTTP {r.status_code}: {r.text[:200]}")
                for line in r.iter_lines():
                    if not line.strip():
                        continue
                    chunk = json.loads(line)
                    if "error" in chunk:
                        raise LLMError(f"ollama error: {chunk['error']}")
                    parts.append(str(chunk.get("message", {}).get("content", "")))
                    tokens += 1
                    if self.progress and tokens % 8 == 0:
                        self.progress(label, tokens)
        except httpx.TimeoutException as e:
            raise LLMError(
                f"ollama timed out after {self.cfg.timeout_seconds:.0f}s "
                "(CPU? raise llm.timeout_seconds or use a smaller profile)"
            ) from e
        except httpx.HTTPError as e:
            raise LLMError(
                f"cannot reach ollama at {self.cfg.base_url} ({type(e).__name__}); "
                "try `ollama serve`"
            ) from e
        except ValueError as e:
            raise LLMError(f"malformed stream from ollama: {e}") from e
        return "".join(parts), tokens

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        body = self._request(system, user, schema)
        key = key_of(body)
        label = label or "llm"
        if self.cache is not None:
            hit = self.cache.get(key)
            if isinstance(hit, dict):
                self.stats.append(CallStats(label, True, 0.0, 0))
                return hit
        start = time.monotonic()
        last: LLMError | None = None
        for _ in range(2):  # one retry: small models occasionally emit broken JSON
            content, tokens = self._generate(body, label)
            try:
                data = parse_json_object(content)
            except LLMError as e:
                last = e
                continue
            if self.progress:
                sys.stderr.write("\n")
            self.stats.append(CallStats(label, False, time.monotonic() - start, tokens))
            if self.cache is not None:
                self.cache.put(key, data)
            return data
        raise LLMError(str(last))
