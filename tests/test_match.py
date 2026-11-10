from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from resume_tailor.match import (
    estimate_years,
    index_for,
    match_all,
    match_requirement,
    render_text,
    shortlist,
    suggest_for_gaps,
)
from resume_tailor.models import Analysis, Requirement
from resume_tailor.resume_io import Resume, load_resume, parse_resume

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
TODAY = date(2026, 11, 10)


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


def R(*terms: str, text: str = "", level: str = "must", category: str = "skill",
      years: int = 0, alt: bool = False) -> Requirement:  # fmt: skip
    return Requirement(
        "r1", text or " ".join(terms), "quote quote", level, category, terms, years, alt
    )


def run(resume: Resume, req: Requirement):  # type: ignore[no-untyped-def]
    return match_requirement(req, resume, index_for(resume), TODAY)


def test_covered_by_tag_with_evidence_ids(resume: Resume) -> None:
    m = run(resume, R("Python"))
    assert m.status == "covered"
    assert {e.bullet_id for e in m.evidence} == {"acme-1", "initech-1"}
    assert all(e.via == "tag" for e in m.evidence)


def test_covered_via_alias_is_disclosed(resume: Resume) -> None:
    m = run(resume, R("Postgres"))
    assert m.status == "covered" and m.evidence[0].bullet_id == "acme-1"
    assert any("matched via alias" in n for n in m.notes)


def test_resume_alias_group_applies(resume: Resume) -> None:
    assert run(resume, R("Pg")).status == "covered"  # user-defined same-group


def test_text_hit_scores_below_tag_hit(resume: Resume) -> None:
    m = run(resume, R("FastAPI"))
    assert m.status == "covered" and m.evidence[0].via == "tag"
    m = run(resume, R("event-driven"))
    assert m.status == "covered" and m.evidence[0].via == "text"
    assert m.evidence[0].score < 3


def test_go_language_vs_word(resume: Resume) -> None:
    assert run(resume, R("Go")).status == "covered"


def test_gap_when_absent(resume: Resume) -> None:
    m = run(resume, R("Rust"))
    assert m.status == "gap" and not m.evidence and not m.skills


def test_java_not_satisfied_by_javascript() -> None:
    r = parse_resume({
        "contact": {"name": "X"},
        "skills": [{"group": "L", "items": ["JavaScript"]}],
        "experience": [{"id": "e", "role": "r", "company": "c", "start": "2020", "end": "2021",
                        "bullets": [{"id": "b1", "text": "Wrote JavaScript front ends.",
                                     "tags": ["javascript"]}]}],
    })  # fmt: skip
    assert run(r, R("Java")).status == "gap"
    assert run(r, R("JS")).status == "covered"  # alias of JavaScript


def test_skill_listed_only_is_partial(resume: Resume) -> None:
    m = run(resume, R("Docker"))
    assert m.status == "partial" and m.skills == ("Docker",) and not m.evidence
    assert "no bullet demonstrates" in m.notes[0]


def test_related_only_is_partial_never_covered(resume: Resume) -> None:
    m = run(resume, R("Kubernetes"))  # resume has Docker: related, not the same
    assert m.status == "partial"
    assert "related" in m.notes[0]


def test_user_related_group_gives_partial() -> None:
    r = parse_resume({
        "contact": {"name": "X"},
        "skills": [{"group": "S", "items": ["Kafka"]}],
        "aliases": [{"related": ["Kafka", "event streaming"]}],
    })  # fmt: skip
    assert run(r, R("event streaming")).status == "partial"


def test_non_skill_requirements_need_judgment(resume: Resume) -> None:
    m = run(resume, R(text="Must be a US citizen", category="citizenship"))
    assert m.status == "review" and "deal-breaker" in m.notes[0]
    assert run(resume, R(text="BS in CS", category="education")).status == "review"


@pytest.mark.parametrize(("years", "status"), [(5, "covered"), (7, "covered"), (10, "partial")])
def test_years_estimate(resume: Resume, years: int, status: str) -> None:
    # Python shown in Acme (2021-06..2026-11 = 66 mo inclusive) + Initech (23 mo) = 89 mo
    m = run(resume, R("Python", years=years))
    assert m.status == status
    assert any("estimate 7.4 yrs" in n for n in m.notes)


def test_estimate_unions_overlapping_roles() -> None:
    r = parse_resume({
        "contact": {"name": "X"},
        "experience": [
            {"id": "a", "role": "r", "company": "c", "start": "2020-01", "end": "2020-12",
             "bullets": [{"id": "ba", "text": "t"}]},
            {"id": "b", "role": "r", "company": "c", "start": "2020-07", "end": "2021-06",
             "bullets": [{"id": "bb", "text": "t"}]},
            {"id": "c", "role": "r", "company": "c", "start": "2015", "end": "2015",
             "bullets": [{"id": "bc", "text": "t"}]},
        ],
    })  # fmt: skip
    assert estimate_years(r, {"ba", "bb"}, TODAY) == 1.5  # Jan 2020..Jun 2021, overlap counted once
    assert estimate_years(r, {"bc"}, TODAY) == 1.0  # year-only dates span the whole year
    assert estimate_years(r, set(), TODAY) == 0.0


def test_match_all_and_render(resume: Resume) -> None:
    reqs = (R("Python"), R("Rust"), R(text="Citizen", category="citizenship"))
    a = Analysis("senior", (), (), reqs)
    result = match_all(a, resume, TODAY)
    assert [m.status for m in result.matches] == ["covered", "gap", "review"]
    out = render_text(result, resume)
    assert "[COVERED]" in out and "[GAP    ]" in out and "covered: 1  partial: 0  gap: 1" in out
    assert "acme-1 [tag: python]" in out or "acme-1 [tag: Python]" in out


# --- suggestions never upgrade ---


class YesLLM:
    def __init__(self) -> None:
        self.calls = 0

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.calls += 1
        return {"supports": True, "reason": "looks relevant"}


def test_suggestions_are_advisory_and_only_for_gaps(resume: Resume) -> None:
    gap = R("batch processing", text="Design distributed batch processing systems")
    covered = R("Python")
    result = match_all(Analysis("mid", (), (), (gap, covered)), resume, TODAY)
    assert [m.status for m in result.matches] == ["gap", "covered"]
    llm = YesLLM()
    out = suggest_for_gaps(result, resume, llm)
    assert [m.status for m in out.matches] == ["gap", "covered"]  # status untouched
    assert out.matches[0].suggestions and not out.matches[1].suggestions
    assert llm.calls == len(out.matches[0].suggestions)
    assert "suggested (unverified)" in render_text(out, resume)


def test_shortlist_ignores_zero_overlap(resume: Resume) -> None:
    assert shortlist(R("zebras", text="Zebra husbandry"), resume) == []
    assert shortlist(R(text="batch jobs migration"), resume)[0] == "acme-2"


# --- multi-term semantics (regression: "Python (Flask) and Terraform" was marked covered) ---


def test_all_terms_required_by_default(resume: Resume) -> None:
    m = run(resume, R("Python", "Flask", "Terraform"))
    assert m.status == "partial"  # Python is real; Flask and Terraform are not in the resume
    assert "not found in resume: Flask" in m.notes
    assert "not found in resume: Terraform" in m.notes
    assert {e.bullet_id for e in m.evidence} == {"acme-1", "initech-1"}  # only Python's evidence


def test_all_terms_covered_is_covered(resume: Resume) -> None:
    assert run(resume, R("Python", "PostgreSQL")).status == "covered"


def test_all_terms_missing_is_gap(resume: Resume) -> None:
    assert run(resume, R("Rust", "Haskell")).status == "gap"


def test_alternatives_use_the_best_option(resume: Resume) -> None:
    m = run(resume, R("Rust", "Python", "Haskell", alt=True))
    assert m.status == "covered" and {e.bullet_id for e in m.evidence} >= {"acme-1"}
    assert run(resume, R("Rust", "Haskell", alt=True)).status == "gap"


def test_spelling_variants_are_one_term_not_two(resume: Resume) -> None:
    # "Postgres" and "PostgreSQL" are one skill; the second must not count as a separate need
    assert run(resume, R("PostgreSQL", "Postgres")).status == "covered"
    assert run(resume, R("Rust", "Rust")).status == "gap"


def test_general_experience_requirement_goes_to_review_not_gap(resume: Resume) -> None:
    m = run(resume, R("software", text="5 years building software", category="experience", years=5))
    assert m.status == "review"
    assert "7.4 yrs" in " ".join(m.notes)  # Jul 2019 .. Nov 2026 across both roles
    m = run(resume, R(text="5 years building software", category="experience", years=5))
    assert m.status == "review" and "7.4 yrs" in m.notes[0]
    # but a *specific missing skill* with years stays a gap
    assert run(resume, R("Rust", category="skill", years=5)).status == "gap"


def test_suggestions_cover_review_items_but_never_deal_breakers(resume: Resume) -> None:
    lead = R(text="Experience leading a team of engineers", category="experience")
    citizen = R(text="Must be a US citizen leading teams", category="citizenship")
    result = match_all(Analysis("mid", (), (), (lead, citizen)), resume, TODAY)
    assert [m.status for m in result.matches] == ["review", "review"]
    llm = YesLLM()
    out = suggest_for_gaps(result, resume, llm)
    assert [m.status for m in out.matches] == ["review", "review"]  # still unscored
    assert out.matches[0].suggestions and not out.matches[1].suggestions


def test_render_shows_terms_and_combinator(resume: Resume) -> None:
    a = Analysis("mid", (), (), (R("Python", "Flask"), R("Rust", "Go", alt=True)))
    out = render_text(match_all(a, resume, TODAY), resume)
    assert "terms: Python + Flask" in out and "terms: Rust | Go" in out


def test_shortlist_survives_inflection(resume: Resume) -> None:
    # "leading ... teams" must reach the bullet "Led a team of 3 engineers"
    r = R(text="Experience leading distributed and remote teams", category="experience")
    assert shortlist(r, resume)[0] == "acme-2"


def test_descriptive_terms_are_not_matched_lexically(resume: Resume) -> None:
    phrase = "building and owning large-scale distributed services"
    m = run(resume, R(phrase, text="Proven track record owning services", category="skill"))
    assert m.status == "review"  # not a GAP: a sentence is not a skill we failed to find
    m = run(resume, R("four-nines (99.99%) SLOs", text="SLO ownership"))
    assert m.status == "review"
    # a real skill next to a phrase is still matched, the phrase is ignored
    assert run(resume, R("Python", phrase)).status == "covered"


def test_unmatched_experience_requirement_is_review_not_gap(resume: Resume) -> None:
    m = run(resume, R("distributed teams", "remote teams", text="Lead remote teams",
                      category="experience"))  # fmt: skip
    assert m.status == "review" and "your judgment" in m.notes[0]
    assert run(resume, R("distributed teams", category="skill")).status == "gap"
