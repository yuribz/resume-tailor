from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from resume_tailor.letter import (
    BODY_BUDGET,
    assemble,
    find_cliches,
    pick_facts,
    word_count,
    write_letter,
)
from resume_tailor.match import match_all
from resume_tailor.models import Analysis, Posting, Requirement
from resume_tailor.resume_io import Resume, load_resume
from resume_tailor.tailor import TailoredResume, tailor
from resume_tailor.verify import build_context

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
TODAY = date(2026, 11, 10)
POSTING = Posting("Globex", "Backend Engineer", "desc", source="file")


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


@pytest.fixture(scope="module")
def setup(resume: Resume) -> tuple[Analysis, TailoredResume]:
    reqs = (
        Requirement("r1", "Python", "q q q q", "must", "skill", ("Python",)),
        Requirement("r2", "PostgreSQL", "q q q q", "must", "skill", ("PostgreSQL",)),
    )
    a = Analysis("mid", ("Build reliable data services", "Own pipelines end to end"), (), reqs)
    return a, tailor(resume, a, match_all(a, resume, TODAY))


class ScriptedLLM:
    def __init__(self, *replies: list[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[str] = []

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.prompts.append(user)
        return {"paragraphs": self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]}


def write(resume: Resume, setup: tuple[Analysis, TailoredResume], llm: ScriptedLLM):  # type: ignore[no-untyped-def]
    a, t = setup
    return write_letter(
        POSTING, a, t, build_context(resume, ["Python", "PostgreSQL", "Terraform"]), llm
    )


GOOD = [
    "Globex's Backend Engineer role is the kind of work I want to do next. At Acme Corp I built "
    "FastAPI microservices handling 2M requests per day on PostgreSQL.",
    "I also led a team of 3 engineers migrating batch jobs to an event-driven pipeline.",
]


def test_clean_letter_passes_untouched(resume: Resume, setup: tuple[Analysis, TailoredResume]) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD))
    assert not r.removed and not r.cliches and r.attempts == 1
    assert "2M requests per day" in r.body and "Globex" in r.body
    assert r.text.startswith("Dear Hiring Team,\n\nI am applying for the Backend Engineer role at Globex.")
    assert r.text.endswith("I would welcome the chance to discuss the role.\n\nSincerely,\nJordan Example")
    assert r.words < 250


def test_unsupported_sentences_are_removed_and_reported(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    bad = GOOD + [
        "I managed 10 engineers and used Terraform daily. I have 12 years of experience.",
        "At Initech I built FastAPI services.",
    ]
    r = write(resume, setup, ScriptedLLM(bad))
    assert "10 engineers" not in r.text and "Terraform" not in r.text
    assert "12 years" not in r.text and "Initech" not in r.text
    kinds = {f.kind for _, fs in r.removed for f in fs}
    assert {"number", "verb", "posting-only", "employer"} <= kinds
    assert len(r.removed) == 3, [s for s, _ in r.removed]
    assert "2M requests per day" in r.body  # honest sentences survive


def test_cliche_triggers_one_corrective_retry(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    llm = ScriptedLLM(["I am passionate about data. I built FastAPI services on PostgreSQL."], GOOD)
    r = write(resume, setup, llm)
    assert r.attempts == 2 and not r.cliches
    assert "passionate" in llm.prompts[1] and "remove these clichés" in llm.prompts[1]


def test_persistent_cliche_is_reported_not_hidden(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    llm = ScriptedLLM(["I am a team player. I built FastAPI services on PostgreSQL."])
    r = write(resume, setup, llm)
    assert r.attempts == 3 and "team player" in r.cliches


def test_overlong_letter_is_retried_then_trimmed_to_budget(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    filler = " ".join(["I built FastAPI microservices on PostgreSQL."] * 60)
    llm = ScriptedLLM([filler])
    r = write(resume, setup, llm)
    assert r.attempts == 3 and "too long" in llm.prompts[1]
    assert word_count(r.body) <= BODY_BUDGET and r.words < 250


def test_facts_are_the_verified_top_bullets(setup: tuple[Analysis, TailoredResume]) -> None:
    facts = pick_facts(setup[1], limit=2)
    assert len(facts) == 2 and facts[0].id == "acme-1"


def test_find_cliches_and_assemble() -> None:
    assert find_cliches("I am writing to apply. A proven track record, fast-paced.") == [
        "I am writing to", "proven track record", "fast-paced",
    ]  # fmt: skip
    assert find_cliches("I built a parser.") == []
    assert assemble("Body.", "Ann") == "Dear Hiring Team,\n\nBody.\n\nSincerely,\nAnn"
    assert assemble("B.", "Ann", "Hi.", "Bye.") == (
        "Dear Hiring Team,\n\nHi.\n\nB.\n\nBye.\n\nSincerely,\nAnn"
    )


def test_tech_unknown_to_resume_and_posting_is_still_removed(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD + ["I also shipped services with Haskell."]))
    assert "Haskell" not in r.text
    assert "entity" in {f.kind for _, fs in r.removed for f in fs}


def test_rejected_sentences_are_fed_back_and_the_clean_draft_wins(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    first = GOOD + ["I managed 10 engineers."]
    llm = ScriptedLLM(first, GOOD)
    r = write(resume, setup, llm)
    assert r.attempts == 2 and not r.removed
    assert "I managed 10 engineers" in llm.prompts[1] and "deleted" in llm.prompts[1]
    assert "number" in llm.prompts[1] and "verb" in llm.prompts[1]  # the reasons are included


def test_best_draft_is_kept_even_if_a_later_one_is_worse(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    worse = ["I managed 10 engineers.", "I have 12 years of experience using Terraform."]
    llm = ScriptedLLM(GOOD + ["I managed 10 engineers."], worse, worse)
    r = write(resume, setup, llm)
    assert r.attempts == 3
    assert len(r.removed) == 1 and "2M requests per day" in r.body  # the first draft, not the last


def test_model_repeating_the_fixed_opening_or_closing_is_dropped(
    resume: Resume, setup: tuple[Analysis, TailoredResume]
) -> None:
    echoed = [
        "I am applying for the Backend Engineer role at Globex. At Acme Corp I built FastAPI "
        "microservices handling 2M requests per day on PostgreSQL.",
        "I would welcome the chance to discuss the role.",
    ]
    r = write(resume, setup, ScriptedLLM(echoed))
    assert "applying" not in r.body and "welcome" not in r.body
    assert "2M requests per day" in r.body
    assert r.text.count("I am applying for") == 1
    assert r.text.count("I would welcome the chance") == 1
    assert not r.removed  # redundant, not untrue: not reported as a rejected claim
