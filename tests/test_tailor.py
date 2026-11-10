from __future__ import annotations

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Any

import pytest

from resume_tailor.match import match_all
from resume_tailor.models import Analysis, Requirement
from resume_tailor.resume_io import Resume, load_resume, parse_resume
from resume_tailor.tailor import (
    MAX_BULLETS,
    bullet_scores,
    order_skills,
    plain_text,
    tailor,
)
from resume_tailor.terms import AliasIndex
from resume_tailor.verify import build_context, verify_line

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
TODAY = date(2026, 11, 10)


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


def req(*terms: str, level: str = "must", rid: str = "r1") -> Requirement:
    return Requirement(rid, " ".join(terms), "quote quote", level, "skill", terms)


def analysis(*reqs: Requirement, keywords: tuple[str, ...] = ()) -> Analysis:
    return Analysis("mid", (), keywords, tuple(reqs))


class RewriteLLM:
    """Fake model: `fn(bullet_text) -> rewrite`."""

    def __init__(self, fn: Callable[[str], str]) -> None:
        self.fn = fn
        self.calls = 0

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.calls += 1
        text = user.split("Resume bullet:\n", 1)[1].split("\n\n", 1)[0]
        return {"text": self.fn(text)}


def run(resume: Resume, a: Analysis, llm: RewriteLLM | None = None, **kw: Any):  # type: ignore[no-untyped-def]
    return tailor(resume, a, match_all(a, resume, TODAY), llm, **kw)


# --- select-only (the default) ---


def test_select_only_never_changes_wording(resume: Resume) -> None:
    t = run(resume, analysis(req("Python"), req("PostgreSQL")))
    master = {b.id: b.text for b in resume.all_bullets()}
    assert t.bullets(), "something must be selected"
    for b in t.bullets():
        assert b.text == master[b.bullet_id] and b.status == "verbatim"


def test_relevant_bullets_come_first_and_every_role_is_kept(resume: Resume) -> None:
    t = run(resume, analysis(req("PostgreSQL"), req("Python")))
    assert [r.entry.id for r in t.roles] == ["acme", "initech"]  # roles keep master order
    assert t.roles[0].bullets[0].bullet_id == "acme-1"  # python+postgresql evidence ranks first
    assert all(len(r.bullets) >= 1 for r in t.roles)


def test_scores_use_verified_evidence_not_suggestions(resume: Resume) -> None:
    a = analysis(req("Python"))
    m = match_all(a, resume, TODAY)
    scores = bullet_scores(m, a, resume)
    assert scores["acme-1"] > 0 and scores["logtail-1"] == 0 and scores["acme-2"] == 0


def test_must_outweighs_nice(resume: Resume) -> None:
    a = analysis(req("Python", level="nice", rid="r1"), req("SQL", level="must", rid="r2"))
    s = bullet_scores(match_all(a, resume, TODAY), a, resume)
    assert s["acme-3"] > s["initech-1"]  # SQL (must) beats Python (nice)


def test_skills_reordered_never_added_or_dropped(resume: Resume) -> None:
    t = run(resume, analysis(req("Go"), req("AWS")))
    before = {i for g in resume.skills for i in g.items}
    after = {i for g in t.skills for i in g.items}
    assert before == after
    flat = [i for g in t.skills for i in g.items]
    assert flat.index("Go") < flat.index("SQL")  # requested skills float to the front of a group
    assert {g.group for g in t.skills} == {g.group for g in resume.skills}


def test_order_skills_uses_aliases(resume: Resume) -> None:
    out = order_skills(resume.skills, ["Postgres"], AliasIndex())
    infra = next(g for g in out if g.group == "Infrastructure")
    assert infra.items[0] == "PostgreSQL"


def test_global_cap_and_min_per_role() -> None:
    bullets = [{"id": f"b{i}", "text": f"Did thing number {i} with Python.", "tags": ["python"]}
               for i in range(9)]  # fmt: skip
    raw = {
        "contact": {"name": "X"},
        "experience": [
            {"id": f"e{j}", "role": "r", "company": f"C{j}", "start": "2020", "end": "2021",
             "bullets": [{**b, "id": f"{b['id']}-{j}"} for b in bullets]}
            for j in range(3)
        ],
    }  # fmt: skip
    r = parse_resume(raw)
    t = run(r, analysis(req("Python")))
    sizes = [len(x.bullets) for x in t.roles]
    assert sum(sizes) <= MAX_BULLETS and min(sizes) >= 1


def test_plain_text_is_single_column_no_markup(resume: Resume) -> None:
    out = plain_text(run(resume, analysis(req("Python"))))
    assert out.startswith("JORDAN EXAMPLE") and "EXPERIENCE" in out
    assert "|" in out.splitlines()[1]  # contact line only
    assert "<" not in out and "**" not in out and "\t" not in out


# --- rephrase: verified or discarded ---


def test_good_rephrase_is_used(resume: Resume) -> None:
    llm = RewriteLLM(lambda t: t.replace("Built", "Developed") if "FastAPI" in t else t)
    t = run(resume, analysis(req("Python")), llm)
    b = next(x for x in t.bullets() if x.bullet_id == "acme-1")
    assert b.status == "rephrased" and b.text.startswith("Developed FastAPI")
    assert verify_line(b.text, resume.bullet("acme-1"), build_context(resume)).ok  # type: ignore[arg-type]


def test_unchanged_rewrite_stays_verbatim(resume: Resume) -> None:
    t = run(resume, analysis(req("Python")), RewriteLLM(lambda t: t))
    assert {b.status for b in t.bullets()} == {"verbatim"}


INFLATE = [
    lambda t: t.replace("3", "10").replace("Led", "Managed"),
    lambda t: t.rstrip(".") + " using Kubernetes and Terraform.",
    lambda t: "Single-handedly " + t[0].lower() + t[1:],
    lambda t: t.replace("Built", "Architected").replace("Maintained", "Architected"),
    lambda t: "Spearheaded transformative organizational improvements across several teams.",
]


@pytest.mark.parametrize("inflate", INFLATE)
def test_malicious_model_cannot_get_inflated_text_into_the_resume(
    resume: Resume, inflate: Callable[[str], str]
) -> None:
    a = analysis(req("Python"), req("Kubernetes"), req("Terraform"))
    t = run(resume, a, RewriteLLM(inflate))
    ctx = build_context(resume, ["Kubernetes", "Terraform"])
    master = {b.id: b for b in resume.all_bullets()}
    for b in t.bullets():
        src = master[b.bullet_id]
        assert b.text == src.text or verify_line(b.text, src, ctx).ok, b
        if b.status == "rejected-rewrite":
            assert b.text == src.text and b.proposal and b.findings


def test_rejected_rewrite_is_kept_for_review_and_can_be_accepted(resume: Resume) -> None:
    llm = RewriteLLM(lambda t: t.replace("Led", "Managed") if t.startswith("Led") else t)
    a = analysis(req("pipelines"))
    t = run(resume, a, llm)
    flagged = t.flagged()
    assert [b.bullet_id for b in flagged] == ["acme-2"]
    assert flagged[0].text.startswith("Led") and flagged[0].proposal.startswith("Managed")
    t2 = run(resume, a, llm, accepted=frozenset({"acme-2"}))
    b = next(x for x in t2.bullets() if x.bullet_id == "acme-2")
    assert b.status == "accepted" and b.text.startswith("Managed")  # the user's explicit override
    assert b in t2.flagged()  # still surfaced in review


def test_roles_are_filled_up_to_the_cap_relevant_first_then_master_order(resume: Resume) -> None:
    # only acme-1 matches; the role's other bullets still follow, in the master's order
    t = run(resume, analysis(req("FastAPI")))
    acme = [b.bullet_id for b in t.roles[0].bullets]
    assert acme == ["acme-1", "acme-2", "acme-3"]
    assert [b.bullet_id for b in t.roles[1].bullets] == ["initech-1"]


def test_per_role_cap_trims_the_least_relevant() -> None:
    raw = {"contact": {"name": "X"}, "experience": [
        {"id": "e", "role": "r", "company": "c", "start": "2020", "end": "2021",
         "bullets": [{"id": f"b{i}", "text": f"Did thing {i}.", "tags": ["rust"] if i == 5 else []}
                     for i in range(6)]}]}  # fmt: skip
    t = run(parse_resume(raw), analysis(req("Rust")))
    ids = [b.bullet_id for b in t.roles[0].bullets]
    assert len(ids) == 4 and ids[0] == "b5" and ids[1:] == ["b0", "b1", "b2"]
