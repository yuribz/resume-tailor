from __future__ import annotations

from typing import Any

import pytest

from resume_tailor.analyze import (
    analyze,
    description_budget,
    find_deal_breakers,
    fit_description,
    parse_analysis,
    quote_in,
)

POSTING = """About us\nWe make widgets.\n\nRequirements:\n- 5+ years of experience with Python
- Experience with PostgreSQL and “AWS”\n- Bonus: Rust\n\nYou must be a U.S. citizen."""


def req(text: str, quote: str, **kw: Any) -> dict[str, Any]:
    base = {"text": text, "quote": quote, "level": "must", "category": "skill",
            "terms": [], "years": 0}  # fmt: skip
    return {**base, **kw}


def test_quote_check_is_whitespace_and_quote_style_tolerant() -> None:
    assert quote_in("5+ years of  experience\nwith Python", POSTING)
    assert quote_in('PostgreSQL and "AWS"', POSTING)
    assert not quote_in("10+ years of experience with Python", POSTING)
    assert not quote_in("Python", POSTING)  # too short to be evidence


def test_fabricated_requirements_are_dropped_and_reported() -> None:
    data = {
        "seniority": "senior", "responsibilities": ["ship"], "keywords": ["python"],
        "requirements": [
            req("Python", "5+ years of experience with Python", terms=["Python"], years=5),
            req("Kubernetes", "Experience running Kubernetes in production", terms=["Kubernetes"]),
            req("Rust", "Bonus: Rust", level="nice", terms=["Rust"]),
        ],
    }  # fmt: skip
    a = parse_analysis(data, POSTING)
    assert [r.text for r in a.requirements] == ["Python", "Rust"]
    assert [r.id for r in a.requirements] == ["r1", "r2"]
    assert a.dropped == ("Kubernetes",)
    assert a.requirements[0].years == 5 and a.requirements[1].level == "nice"


def test_defensive_coercion_and_dedup() -> None:
    q = "5+ years of experience with Python"
    data = {
        "seniority": "wizard",
        "requirements": [
            req("Python", q, level="??", category="??", years=-3, terms="oops"),
            req("python", q),  # duplicate
            "junk",
            req("", q),
        ],
    }
    a = parse_analysis(data, POSTING)
    assert a.seniority == "unknown" and len(a.requirements) == 1
    r = a.requirements[0]
    assert (r.level, r.category, r.years, r.terms) == ("must", "other", 0, ())
    assert parse_analysis({}, POSTING).requirements == ()


@pytest.mark.parametrize(
    "text",
    [
        "Active TS/SCI clearance required.",
        "Must be a U.S. citizen or permanent resident.",
        "We are unable to provide visa sponsorship at this time.",
        "Sponsorship is not available for this role.",
        "This role is subject to ITAR.",
        "US persons only.",
        "US citizens only.",
        "Only U.S. citizens will be considered.",
        "Open to United States citizens and green card holders.",
    ],
)
def test_deal_breakers_detected(text: str) -> None:
    assert find_deal_breakers(f"Intro.\n{text}\nOutro.") == (text,)


def test_deal_breakers_no_false_positive() -> None:
    assert find_deal_breakers("We sponsor meetups. Our persons of interest are customers.") == ()
    assert find_deal_breakers("Remote friendly, great benefits.") == ()


def test_fit_description_keeps_signal_and_order() -> None:
    boiler = "Our history is long and storied. " * 30
    text = f"{boiler}\n\nRequirements: 3 years of Go.\n\n{boiler}\n\nYou will build APIs."
    out = fit_description(text, 200)
    assert len(out) <= 200
    assert out.index("Requirements") < out.index("You will")
    assert "storied" not in out
    assert fit_description("short", 100) == "short"
    assert len(fit_description("x" * 5000, 100)) == 100


def test_budget_scales_with_context() -> None:
    assert description_budget(4096) < description_budget(8192)
    assert description_budget(100) == 2000


class FakeLLM:
    def __init__(self, reply: dict[str, Any]) -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.calls.append((system, user))
        return self.reply


def test_analyze_end_to_end_with_fake_llm() -> None:
    llm = FakeLLM({
        "seniority": "senior", "responsibilities": [], "keywords": [],
        "requirements": [req("Python", "5+ years of experience with Python", terms=["Python"])],
    })  # fmt: skip
    a = analyze("Backend Engineer", "Acme", POSTING, llm, 8192)
    assert a.requirements[0].terms == ("Python",)
    assert a.deal_breakers == ("You must be a U.S. citizen.",)
    assert "Backend Engineer" in llm.calls[0][1] and "POSTING:" in llm.calls[0][1]


def test_deal_breaker_in_truncated_part_is_still_found() -> None:
    filler = "Filler text here. " * 400
    long = f"Requirements: Python.\n\n{filler}\n\nUS citizenship required."
    llm = FakeLLM({"seniority": "mid", "requirements": []})
    a = analyze("T", "C", long, llm, 2048)
    assert any("citizenship" in d.lower() for d in a.deal_breakers)


def test_alternatives_flag_needs_option_words_in_the_quote() -> None:
    text = "Experience with AWS, GCP or Azure.\nExperience with Python and Terraform required."
    data = {"requirements": [
        req("Cloud", "Experience with AWS, GCP or Azure.", alternatives=True),
        req("Py+TF", "Experience with Python and Terraform required", alternatives=True),
        req("Cloud2", "Experience with AWS, GCP or Azure.", alternatives=False),
    ]}  # fmt: skip
    a = parse_analysis(data, text)
    # the model claiming "alternatives" for an all-of quote is ignored
    assert [r.alternatives for r in a.requirements] == [True, False, False]
