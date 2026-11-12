from __future__ import annotations

import dataclasses
import json
import re
import shutil
import subprocess
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pytest

from resume_tailor import pipeline as pipeline_mod
from resume_tailor.cli import main
from resume_tailor.config import LLMConfig
from resume_tailor.match import match_all
from resume_tailor.models import Analysis, Posting, Requirement
from resume_tailor.outputs import output_dir, slug, up_to_date, write_outputs
from resume_tailor.pipeline import Options, Result, code_fingerprint, run_key, run_pipeline
from resume_tailor.render import (
    RESUME_LAYOUTS,
    _resume_doc,
    latin1_safe,
    letter_markdown,
    match_markdown,
    resume_markdown,
    resume_pdf,
    resume_pdf_fitted,
)
from resume_tailor.report import review_text
from resume_tailor.resume_io import Resume, load_resume
from resume_tailor.tailor import tailor

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
TODAY = date(2026, 11, 10)
POSTING = Posting("Globex", "Backend Engineer", "Need Python and Rust. US citizens only.",
                  source="file", ref="42")  # fmt: skip


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


class FakeLLM:
    """Answers by schema: analysis, suggestion, rephrase, or letter."""

    def __init__(self) -> None:
        self.calls = 0

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.calls += 1
        first = next(iter(schema["properties"]))
        if first == "seniority":
            q = "Need Python and Rust"
            return {"seniority": "mid", "responsibilities": ["Build services"], "keywords": [],
                    "requirements": [
                        {"text": "Python", "quote": q, "level": "must", "category": "skill",
                         "terms": ["Python"], "years": 0, "alternatives": False},
                        {"text": "Rust", "quote": q, "level": "must", "category": "skill",
                         "terms": ["Rust"], "years": 0, "alternatives": False}]}  # fmt: skip
        if first == "paragraphs":
            return {"paragraphs": ["At Acme Corp I built FastAPI microservices handling 2M "
                                   "requests per day on PostgreSQL. I managed 10 engineers. "
                                   "I haven't worked with Rust yet, but I'm keen to learn it. "
                                   "I built FastAPI microservices on PostgreSQL for resilient "
                                   "low-latency traffic."]}
        if first == "text":  # rephrase: a rewrite that inflates the verb
            return {"text": user.split("Resume bullet:\n", 1)[1].split("\n\n")[0]
                    .replace("Led", "Managed")}  # fmt: skip
        return {"supports": False, "reason": "no"}


def result(resume: Resume, **kw: Any) -> Result:
    return run_pipeline(POSTING, resume, FakeLLM(), 8192, Options(**kw), TODAY)


# --- ATS-friendly resume ---


def test_resume_markdown_is_single_column_plain_text(resume: Resume) -> None:
    md = resume_markdown(result(resume).tailored)
    lines = md.splitlines()
    assert lines[0] == "# Jordan Example"
    assert [ln for ln in lines if ln.startswith("#")] == [
        "# Jordan Example", "## Summary", "## Skills", "## Experience",
        "### Software Engineer, Acme Corp", "### Junior Developer, Initech",
        "## Education", "### B.S. Computer Science, State University", "## Certifications",
    ]  # fmt: skip
    assert not any(ln.lstrip().startswith("|") for ln in lines), "no tables"
    assert "<" not in md and "![" not in md and "**" not in md
    assert all(ord(ch) < 0x2000 for ch in md), "no emoji or icon glyphs"
    assert "- Led a team of 3 engineers" in md


def test_letter_and_match_markdown(resume: Resume) -> None:
    r = result(resume)
    assert r.letter is not None
    assert "managed 10 engineers" not in letter_markdown(r.letter)
    md = match_markdown(r, resume)
    for needle in ("## Possible deal-breakers", "US citizens only", "### Gap: Rust",
                   "### Covered: Python", "## Cover letter sentences removed",
                   "I managed 10 engineers", "## Cover letter: skills it names without claiming",
                   "- **Rust**: I haven't worked with Rust yet",
                   "## Cover letter: sentences worded beyond your bullets",
                   "resilient low-latency traffic"):  # fmt: skip
        assert needle in md, needle


# --- PDF ---


def test_latin1_safe_maps_punctuation_and_never_raises() -> None:
    assert latin1_safe("“led” — 5… • Ж") == '"led" - 5... - ?'


def test_pdf_has_a_real_text_layer(resume: Resume) -> None:
    pdf = resume_pdf(result(resume).tailored)
    assert pdf.startswith(b"%PDF")
    if not shutil.which("pdftotext"):
        pytest.skip("pdftotext not installed")
    out = subprocess.run(["pdftotext", "-layout", "-", "-"], input=pdf, capture_output=True,
                         check=True).stdout.decode()  # fmt: skip
    assert "JORDAN EXAMPLE".lower() in out.lower() or "Jordan Example" in out
    assert "Led a team of 3 engineers" in re.sub(r"\s+", " ", out)
    assert out.index("EXPERIENCE") < out.index("EDUCATION")


# --- output directory, files, state ---


def test_slug_and_output_dir_name(resume: Resume) -> None:
    assert slug("Staff Engineer, Cloud (Remote)!") == "staff-engineer-cloud-remote"
    assert slug("???") == "x"
    assert output_dir(Path("o"), POSTING).name == "globex-backend-engineer-42"
    no_ref = Posting("A", "B", "text")
    assert output_dir(Path("o"), no_ref).name == f"a-b-{no_ref.content_hash()[:8]}"


def test_write_outputs_and_state_roundtrip(resume: Resume, tmp_path: Path) -> None:
    r = result(resume)
    opts = Options()
    out, files = write_outputs(tmp_path, r, resume, "k1", "qwen3:14b", opts)
    assert files == ["cover_letter.md", "cover_letter.pdf", "match.md", "resume.md", "resume.pdf"]
    state = json.loads((out / "state.json").read_text(encoding="utf-8"))
    assert state["key"] == "k1" and state["deal_breakers"] == ["US citizens only."]
    assert [x["status"] for x in state["requirements"]] == ["covered", "gap"]
    assert state["letter"]["removed"][0]["sentence"].startswith("I managed 10")
    text = review_text(state, str(out))
    assert "GAPS (1)" in text and "Rust" in text and "DEAL-BREAKERS?" in text
    assert "removed: I managed 10 engineers." in text


def test_state_is_deterministic(resume: Resume, tmp_path: Path) -> None:
    a, _ = write_outputs(tmp_path / "a", result(resume), resume, "k", "m", Options())
    b, _ = write_outputs(tmp_path / "b", result(resume), resume, "k", "m", Options())
    for name in ("state.json", "resume.md", "match.md", "cover_letter.md"):
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_review_of_flagged_rewrite(resume: Resume) -> None:
    r = result(resume, rephrase=True)
    state = {"posting": {"title": "T", "company": "C", "source": "file"}, "model": "m",
             "requirements": [], "flagged": [], "files": [], "letter": None,
             "deal_breakers": []}  # fmt: skip
    from resume_tailor.outputs import build_state

    state = build_state(r, "k", "m", Options(rephrase=True), [])
    text = review_text(state)
    assert "acme-2 (rejected, original kept)" in text
    assert "verb 'managed'" in text and "--accept acme-2" in text


# --- idempotency ---


def test_run_key_changes_only_when_inputs_change(tmp_path: Path) -> None:
    f = tmp_path / "m.yaml"
    f.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    llm = LLMConfig()
    base = run_key(f, POSTING, llm, Options(), TODAY)
    assert base == run_key(f, POSTING, llm, Options(), TODAY)
    assert base == run_key(f, POSTING, llm, Options(), date(2026, 11, 28))  # same month
    changed = [
        run_key(f, POSTING, llm, Options(), date(2026, 12, 1)),
        run_key(f, Posting("Globex", "Backend Engineer", "Different text."), llm, Options(), TODAY),
        run_key(f, POSTING, LLMConfig(model="qwen3:4b"), Options(), TODAY),
        run_key(f, POSTING, LLMConfig(num_ctx=4096), Options(), TODAY),
        run_key(f, POSTING, llm, Options(rephrase=True), TODAY),
        run_key(f, POSTING, llm, Options(accepted=frozenset({"acme-2"})), TODAY),
        run_key(f, POSTING, llm, Options(letter=False), TODAY),
    ]
    f.write_text(f.read_text(encoding="utf-8") + "\n# edit\n", encoding="utf-8")
    changed.append(run_key(f, POSTING, llm, Options(), TODAY))
    assert len({base, *changed}) == len(changed) + 1, "every change must produce a new key"


def test_up_to_date_requires_matching_key_and_files(resume: Resume, tmp_path: Path) -> None:
    out, _ = write_outputs(tmp_path, result(resume), resume, "k1", "m", Options())
    assert up_to_date(out, "k1") is not None
    assert up_to_date(out, "other") is None
    (out / "resume.pdf").unlink()
    assert up_to_date(out, "k1") is None  # a deleted file means regenerate
    (out / "state.json").write_text("{broken", encoding="utf-8")
    assert up_to_date(out, "k1") is None
    assert up_to_date(tmp_path / "missing", "k1") is None


def chat_client(llm: FakeLLM) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        reply = llm.chat_json("", "", body["format"])
        lines = [json.dumps({"message": {"content": json.dumps(reply)}, "done": False}),
                 json.dumps({"message": {"content": ""}, "done": True})]  # fmt: skip
        return httpx.Response(200, content="\n".join(lines).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_tailor_twice_reuses_the_result_without_calling_the_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(f"resume: {SAMPLE}\ncache_dir: {tmp_path / 'c'}\n", encoding="utf-8")
    job = tmp_path / "job.txt"
    job.write_text(POSTING.description, encoding="utf-8")
    llm = FakeLLM()
    client = chat_client(llm)
    argv = ["tailor", "-c", str(cfg), "--file", str(job), "--company", "Globex", "--title", "Eng"]
    assert main(argv, client) == 0
    first_calls = llm.calls
    assert first_calls >= 2
    out_dir = next((tmp_path / "output").iterdir())
    stamp = (out_dir / "resume.pdf").stat().st_mtime_ns
    capsys.readouterr()
    assert main(argv, client) == 0
    assert llm.calls == first_calls, "an up-to-date run must not touch the model"
    assert "up to date, reused" in capsys.readouterr().out
    assert (out_dir / "resume.pdf").stat().st_mtime_ns == stamp, "and must not rewrite files"
    assert main([*argv, "--force"], client) == 0
    assert llm.calls == first_calls, "--force rebuilds files but per-call answers stay cached"
    assert (out_dir / "resume.pdf").stat().st_mtime_ns != stamp, "--force must rewrite the files"


def test_review_command_errors_cleanly(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["review", str(tmp_path)]) == 1
    assert "cannot read" in capsys.readouterr().err


def test_match_results_feed_tailor_consistently(resume: Resume) -> None:
    a = Analysis("mid", (), (), (Requirement("r1", "Python", "q q q q", "must", "skill",
                                             ("Python",)),))  # fmt: skip
    t = tailor(resume, a, match_all(a, resume, TODAY))
    assert t.roles[0].bullets[0].bullet_id == "acme-1"


def test_changed_code_invalidates_saved_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    f = tmp_path / "m.yaml"
    f.write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    before = run_key(f, POSTING, LLMConfig(), Options(), TODAY)
    assert code_fingerprint() == code_fingerprint() and len(code_fingerprint()) == 12
    monkeypatch.setattr(pipeline_mod, "code_fingerprint", lambda: "a-different-version")
    assert run_key(f, POSTING, LLMConfig(), Options(), TODAY) != before


def _repeated(resume: Resume, times: int):  # type: ignore[no-untyped-def]
    t = result(resume).tailored
    return dataclasses.replace(t, roles=t.roles * times)


def test_resume_pdf_is_shrunk_to_one_page_without_cutting_content(resume: Resume) -> None:
    t = _repeated(resume, 5)
    assert _resume_doc(t, True, RESUME_LAYOUTS[0]).page_no() > 1  # overflows at full size
    pdf, pages = resume_pdf_fitted(t)
    assert pages == 1
    # reformatting only: every role is still there (5 copies of each employer line in markdown)
    assert resume_markdown(t).count(t.roles[0].entry.company) == 5


def test_resume_that_cannot_fit_is_reported_not_truncated(resume: Resume) -> None:
    t = _repeated(resume, 10)
    _, pages = resume_pdf_fitted(t)
    assert pages > 1


def test_a_short_resume_keeps_the_roomy_default_layout(resume: Resume) -> None:
    t = result(resume).tailored
    assert _resume_doc(t, True, RESUME_LAYOUTS[0]).page_no() == 1
    assert resume_pdf(t) == bytes(_resume_doc(t, True, RESUME_LAYOUTS[0]).output())


def test_pdf_bytes_do_not_depend_on_the_clock(resume: Resume) -> None:
    pdf = resume_pdf(result(resume).tailored)
    assert b"D:20000101000000" in pdf  # a pinned date, so equal inputs give equal bytes
