from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from resume_tailor.cache import JsonCache
from resume_tailor.config import LLMConfig
from resume_tailor.llm import LLMError, OllamaLLM, parse_json_object

SCHEMA = {"type": "object", "properties": {"a": {"type": "integer"}}}


def stream(*texts: str) -> bytes:
    lines = [json.dumps({"message": {"content": t}, "done": False}) for t in texts]
    lines.append(json.dumps({"message": {"content": ""}, "done": True}))
    return "\n".join(lines).encode()


def make(
    handler: object, cache: JsonCache | None = None
) -> tuple[OllamaLLM, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def h(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)  # type: ignore[operator, no-any-return]

    client = httpx.Client(transport=httpx.MockTransport(h))
    return OllamaLLM(LLMConfig(), client, cache), seen


def test_parse_json_object_variants() -> None:
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object('<think>hm</think>\n```json\n{"a": 2}\n```') == {"a": 2}
    for bad in ("nope", "[1]", ""):
        with pytest.raises(LLMError):
            parse_json_object(bad)


def test_request_is_local_nonthinking_and_schema_constrained() -> None:
    llm, seen = make(lambda r: httpx.Response(200, content=stream('{"a"', ": 1}")))
    assert llm.chat_json("sys", "usr", SCHEMA) == {"a": 1}
    req = seen[0]
    body = json.loads(req.content)
    assert req.url == "http://localhost:11434/api/chat"
    assert body["think"] is False and body["format"] == SCHEMA
    assert body["options"]["temperature"] == 0.1
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


def test_cache_hit_skips_the_model(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path)
    llm, seen = make(lambda r: httpx.Response(200, content=stream('{"a": 1}')), cache)
    llm.chat_json("s", "u", SCHEMA)
    llm.chat_json("s", "u", SCHEMA)
    llm.chat_json("s", "different", SCHEMA)
    assert len(seen) == 2
    assert [c.cached for c in llm.stats] == [False, True, False]


def test_retries_once_on_bad_json_then_gives_up() -> None:
    replies = iter([stream("not json"), stream('{"a": 3}')])
    llm, seen = make(lambda r: httpx.Response(200, content=next(replies)))
    assert llm.chat_json("s", "u", SCHEMA) == {"a": 3}
    assert len(seen) == 2
    llm, seen = make(lambda r: httpx.Response(200, content=stream("junk")))
    with pytest.raises(LLMError, match="valid JSON"):
        llm.chat_json("s", "u", SCHEMA)
    assert len(seen) == 2


def test_errors_are_actionable() -> None:
    llm, _ = make(lambda r: httpx.Response(404))
    with pytest.raises(LLMError, match="ollama pull qwen3:14b"):
        llm.chat_json("s", "u", SCHEMA)

    def refuse(r: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    llm, _ = make(refuse)
    with pytest.raises(LLMError, match="ollama serve"):
        llm.chat_json("s", "u", SCHEMA)

    def slow(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow")

    llm, _ = make(slow)
    with pytest.raises(LLMError, match="timed out"):
        llm.chat_json("s", "u", SCHEMA)

    err = json.dumps({"error": "model requires more memory"}).encode()
    llm, _ = make(lambda r: httpx.Response(200, content=err))
    with pytest.raises(LLMError, match="more memory"):
        llm.chat_json("s", "u", SCHEMA)


def test_corrupt_cache_entry_is_a_miss(tmp_path: Path) -> None:
    cache = JsonCache(tmp_path)
    llm, seen = make(lambda r: httpx.Response(200, content=stream('{"a": 1}')), cache)
    llm.chat_json("s", "u", SCHEMA)
    for f in tmp_path.rglob("*.json"):
        f.write_text("{broken", encoding="utf-8")
    assert llm.chat_json("s", "u", SCHEMA) == {"a": 1}
    assert len(seen) == 2
