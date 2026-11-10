from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from resume_tailor.cli import main
from resume_tailor.compare import (
    ModelRun,
    check_models_pulled,
    pair_requirements,
    render_comparison,
)
from resume_tailor.config import Config, parse_config
from resume_tailor.llm import CallStats
from resume_tailor.models import Posting
from resume_tailor.pipeline import Options, run_pipeline
from resume_tailor.resume_io import load_resume, parse_resume
from tests.test_importer import DRAFT, SOURCE

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
POSTING = Posting("Globex", "Backend Engineer", "Need Python and Rust. US citizens only.",
                  source="file", ref="42")  # fmt: skip
QUOTE = "Need Python and Rust"


def analysis_reply(terms: list[str], statuses_extra: bool = False) -> dict[str, Any]:
    reqs = [{"text": t, "quote": QUOTE, "level": "must", "category": "skill", "terms": [t],
             "years": 0, "alternatives": False} for t in terms]  # fmt: skip
    if statuses_extra:
        reqs.append({"text": "Fast", "quote": "US citizens only", "level": "nice",
                     "category": "other", "terms": [], "years": 0, "alternatives": False})
    return {"seniority": "mid", "responsibilities": [], "keywords": [], "requirements": reqs}


class ModelLLM:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        first = next(iter(schema["properties"]))
        if first == "seniority":
            return self.reply
        if first == "paragraphs":
            return {"paragraphs": ["I built FastAPI microservices handling 2M requests per day."]}
        return {"supports": False, "reason": ""}


def run_for(model: str, reply: dict[str, Any], seconds: float, tokens: int) -> ModelRun:
    resume = load_resume(SAMPLE)
    r = run_pipeline(POSTING, resume, ModelLLM(reply), 8192, Options(), date(2026, 11, 10))
    return ModelRun(model, r, (CallStats("analyze", False, seconds, tokens),))


def test_render_comparison_shows_differences_and_speed() -> None:
    a = run_for("small", analysis_reply(["Python", "Rust"]), 2.0, 100)
    b = run_for("big", analysis_reply(["Python"], statuses_extra=True), 8.0, 200)
    text = render_comparison([a, b])
    assert "small" in text and "big" in text
    assert "requirements found" in text and "tokens/second" in text
    assert "50" in text and "25" in text  # 100/2s and 200/8s
    assert "only small found: Rust" in text
    assert "only big found: Fast" in text
    assert "DIFFERENCES: small vs big" in text


def test_identical_runs_report_no_differences() -> None:
    a = run_for("a", analysis_reply(["Python"]), 1.0, 10)
    b = run_for("b", analysis_reply(["Python"]), 1.0, 10)
    assert "none: identical" in render_comparison([a, b])


def test_cached_timing_note() -> None:
    a = run_for("a", analysis_reply(["Python"]), 1.0, 10)
    cached = ModelRun("b", a.result, (CallStats("analyze", True, 0.0, 0),))
    assert "cached calls took no time" in render_comparison([a, cached])


def cfg_for(tmp_path: Path) -> Config:
    return parse_config({"resume": str(SAMPLE), "cache_dir": str(tmp_path / "c")},
                        tmp_path / "config.yaml")  # fmt: skip


def tags_client(models: list[str] | None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if models is None:
            raise httpx.ConnectError("refused")
        return httpx.Response(200, json={"models": [{"name": m} for m in models]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_check_models_pulled(tmp_path: Path) -> None:
    cfg = cfg_for(tmp_path)
    assert check_models_pulled(cfg, tags_client(["a", "b:latest"]), ["a", "b"]) == ""
    msg = check_models_pulled(cfg, tags_client(["a"]), ["a", "qwen3:4b"])
    assert msg == "not pulled: ollama pull qwen3:4b"
    assert "cannot reach" in check_models_pulled(cfg, tags_client(None), ["a"])


def per_model_client(replies: dict[str, dict[str, Any]], pulled: list[str]) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(200, json={"models": [{"name": m} for m in pulled]})
        body = json.loads(request.content)
        reply = ModelLLM(replies[body["model"]]).chat_json("", "", body["format"])
        lines = [json.dumps({"message": {"content": json.dumps(reply)}, "done": False}),
                 json.dumps({"message": {"content": ""}, "done": True})]  # fmt: skip
        return httpx.Response(200, content="\n".join(lines).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def write_cfg(tmp_path: Path) -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"resume: {SAMPLE}\ncache_dir: {tmp_path / 'c'}\n", encoding="utf-8")
    job = tmp_path / "job.txt"
    job.write_text(POSTING.description, encoding="utf-8")
    return cfg


def test_compare_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = write_cfg(tmp_path)
    client = per_model_client(
        {"m1": analysis_reply(["Python", "Rust"]), "m2": analysis_reply(["Python"])}, ["m1", "m2"]
    )
    argv = ["compare", "-c", str(cfg), "--file", str(tmp_path / "job.txt"), "--models", "m1,m2"]
    assert main(argv, client) == 0
    out = capsys.readouterr().out
    assert "COMPARISON" in out and "only m1 found: Rust" in out


def test_compare_command_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = write_cfg(tmp_path)
    job = str(tmp_path / "job.txt")
    assert main(["compare", "-c", str(cfg), "--file", job, "--models", "m1"],
                per_model_client({}, ["m1"])) == 1  # fmt: skip
    assert "two or more" in capsys.readouterr().err
    assert main(["compare", "-c", str(cfg), "--file", job, "--models", "m1,zz"],
                per_model_client({}, ["m1"])) == 1  # fmt: skip
    assert "ollama pull zz" in capsys.readouterr().err


def test_import_command_writes_a_draft_and_never_the_master(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "resume.md"
    src.write_text(SOURCE, encoding="utf-8")
    master = tmp_path / "resume" / "master.yaml"
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"resume: {master}\ncache_dir: {tmp_path / 'c'}\n", encoding="utf-8")

    def handler(request: httpx.Request) -> httpx.Response:
        lines = [json.dumps({"message": {"content": json.dumps(DRAFT)}, "done": False}),
                 json.dumps({"message": {"content": ""}, "done": True})]  # fmt: skip
        return httpx.Response(200, content="\n".join(lines).encode())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    assert main(["import", str(src), "-c", str(cfg)], client) == 0
    draft = tmp_path / "resume" / "master.draft.yaml"
    out = capsys.readouterr().out
    assert draft.exists() and "marked CHECK" in out and f"mv {draft} {master}" in out
    assert not master.exists(), "the master is only ever written by you"
    assert parse_resume(yaml.safe_load(draft.read_text(encoding="utf-8"))).contact.name
    assert main(["import", str(src), "-c", str(cfg)], client) == 1  # refuses to overwrite
    assert "exists" in capsys.readouterr().err
    assert main(["import", str(src), "-c", str(cfg), "--out", str(master)], client) == 1
    assert "will not overwrite your master" in capsys.readouterr().err
    assert main(["import", str(src), "-c", str(cfg), "--force"], client) == 0


def test_import_too_long_for_the_profile(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = tmp_path / "resume.md"
    src.write_text("x " * 20000, encoding="utf-8")
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"resume: {tmp_path / 'm.yaml'}\nllm: {{profile: light}}\n", encoding="utf-8")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    assert main(["import", str(src), "-c", str(cfg)], client) == 1
    assert "heavier" in capsys.readouterr().err


def _m(terms: list[str], quote: str = QUOTE, text: str = "", status: str = "covered") -> Any:
    from resume_tailor.models import Requirement, RequirementMatch

    r = Requirement("r", text or " ".join(terms), quote, "must", "skill", tuple(terms))
    return RequirementMatch(r, status)


def test_pairing_ignores_different_terms_for_the_same_single_quote() -> None:
    a, b = _m(["four-nines", "SLOs"], "own services at four nines"), _m([], "own services at four nines")
    pairs, only_a, only_b = pair_requirements([a], [b])
    assert pairs == [(a, b)] and not only_a and not only_b


def test_pairing_uses_terms_when_a_quote_has_several_requirements() -> None:
    py, rs = _m(["Python"]), _m(["Rust"])
    pairs, only_a, only_b = pair_requirements([py, rs], [_m(["Python"])])
    assert len(pairs) == 1 and pairs[0][0] is py
    assert only_a == [rs] and only_b == []


def test_terms_difference_is_reported_when_statuses_agree() -> None:
    a = run_for("a", analysis_reply(["Python"]), 1.0, 10)
    b = run_for("b", analysis_reply(["PostgreSQL"]), 1.0, 10)  # both covered, one shared quote
    text = render_comparison([a, b])
    assert "skill terms differ" in text and "[python] vs [postgresql]" in text
    assert "status differs" not in text
