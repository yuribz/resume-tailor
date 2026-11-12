from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import pytest

from resume_tailor.letter import (
    BODY_BUDGET,
    CLOSING,
    MAX_ATTEMPTS,
    MAX_REPAIRS,
    _fit,
    assemble,
    find_cliches,
    style_problems,
    word_count,
    write_letter,
)
from resume_tailor.letter_plan import MAX_PER_OWNER, Plan, build_plan
from resume_tailor.match import match_all
from resume_tailor.models import Analysis, MatchResult, Posting, Requirement
from resume_tailor.resume_io import Resume, load_resume
from resume_tailor.tailor import TailoredResume, tailor
from resume_tailor.verify import build_context, split_sentences

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
TODAY = date(2026, 11, 10)
POSTING = Posting("Globex", "Backend Engineer", "desc", source="file")
TERMS = ["Python", "PostgreSQL", "Terraform", "MySQL", "Go", "Kafka"]


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


@pytest.fixture(scope="module")
def setup(resume: Resume) -> tuple[Analysis, MatchResult, TailoredResume]:
    reqs = (
        Requirement("r1", "Python", "q q q q", "must", "skill", ("Python",)),
        Requirement("r2", "PostgreSQL", "q q q q", "must", "skill", ("PostgreSQL",)),
        Requirement("r3", "Terraform", "q q q q", "must", "skill", ("Terraform",)),
        Requirement("r4", "MySQL", "q q q q", "nice", "skill", ("MySQL",)),
        Requirement("r5", "Go", "q q q q", "nice", "skill", ("Go",)),
    )
    a = Analysis("mid", ("Build reliable data services", "Own pipelines end to end"), (), reqs)
    m = match_all(a, resume, TODAY)
    return a, m, tailor(resume, a, m)


class ScriptedLLM:
    """Drafts come from `replies`; repair calls (schema asks for a "sentence") from `repairs`."""

    def __init__(self, *replies: list[str], repairs: tuple[str, ...] = ()) -> None:
        self.replies = list(replies)
        self.repairs = list(repairs)
        self.prompts: list[str] = []  # drafting prompts only
        self.repair_prompts: list[str] = []

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        if "sentence" in schema["properties"]:
            self.repair_prompts.append(user)
            return {"sentence": self.repairs.pop(0) if self.repairs else ""}
        self.prompts.append(user)
        return {"paragraphs": self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]}


def write(resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume], llm: ScriptedLLM):  # type: ignore[no-untyped-def]
    a, m, t = setup
    return write_letter(POSTING, a, t, build_context(resume, TERMS), llm, m)


# A letter in a human voice: names where things happened, ties them to the role, admits a gap.
GOOD = [
    "Globex's Backend Engineer role caught my eye because it sits right where my own work has "
    "been: Python services that other teams depend on. At Acme Corp I built FastAPI "
    "microservices handling 2M requests per day on PostgreSQL, so reliability under real load "
    "is something I think about daily.",
    "Pipelines are the other half of that story. Also at Acme Corp, I led a team of 3 engineers "
    "migrating batch jobs to an event-driven pipeline, which taught me how much planning a "
    "migration takes. Before that, at Initech, I maintained internal Django tools used by 40 "
    "support staff, my first lesson in building for people who rely on the software.",
    "I haven't worked with Terraform yet, but I'm keen to learn it. My PostgreSQL work at Acme "
    "Corp carries over to MySQL, so the data side would feel familiar from the first week.",
    "I'd welcome the chance to talk about how I could help the team at Globex.",
]


def test_human_letter_passes_untouched_and_names_employers(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD))
    assert not r.removed and not r.cliches and not r.style and r.attempts == 1
    assert "Acme Corp" in r.body and "Initech" in r.body and "Globex" in r.body
    assert "2M requests per day" in r.body
    assert r.text.startswith("Dear Hiring Team,\n\nGlobex's Backend Engineer role")
    assert "I am applying for" not in r.text  # the model's own opening is used, not ours
    assert CLOSING not in r.text  # it already invited a conversation
    assert word_count(r.text) <= 360


def test_gap_and_bridge_sentences_survive_and_are_reported_as_bends(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD))
    assert "haven't worked with Terraform yet" in r.body and "carries over to MySQL" in r.body
    assert {skill for skill, _ in r.bends} == {"Terraform", "MySQL"}


def test_fixed_opening_and_closing_only_fill_what_the_model_left_out(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    bare = [
        "I built FastAPI microservices handling 2M requests per day on PostgreSQL at Acme Corp. "
        "Reliability under that load shaped how I write services.",
        "I haven't worked with Terraform yet, but I'm keen to learn it.",
    ]
    r = write(resume, setup, ScriptedLLM(bare))
    assert r.text.count("I am applying for the Backend Engineer role at Globex.") == 1
    assert r.text.count(CLOSING) == 1


def test_prompt_carries_labelled_facts_bridges_and_gaps(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    llm = ScriptedLLM(GOOD)
    write(resume, setup, llm)
    p = llm.prompts[0]
    assert "[Software Engineer at Acme Corp (2021-present)]" in p
    assert "[Junior Developer at Initech (2019-2021)]" in p
    assert "personal project logtail" in p
    assert "NOT YET DONE" in p and "Terraform" in p
    assert "BRIDGES" in p and "MySQL" in p and "PostgreSQL" in p
    assert "ROLE DETAILS" in p and "Own pipelines end to end" in p


def test_no_model_output_skips_verification(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    """Regression: a final 'cohesion' pass used to rewrite the letter after verification."""
    llm = ScriptedLLM(GOOD, GOOD + ["I managed 10 engineers and used Terraform daily."])
    r = write(resume, setup, llm)
    assert len(llm.prompts) <= MAX_ATTEMPTS
    assert "10 engineers" not in r.text and "used Terraform" not in r.text


def test_unsupported_sentences_are_removed_and_reported(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    bad = GOOD + [
        "I managed 10 engineers and used Terraform daily. I have 12 years of experience.",
        "At Initech I built FastAPI services.",
    ]
    r = write(resume, setup, ScriptedLLM(bad))
    assert "10 engineers" not in r.text and "used Terraform" not in r.text
    assert "12 years" not in r.text and "built FastAPI services at Initech" not in r.text
    assert "At Initech I built FastAPI" not in r.text
    kinds = {f.kind for _, fs in r.removed for f in fs}
    assert {"number", "verb", "employer"} <= kinds
    assert "2M requests per day" in r.body  # honest sentences survive


def test_cliche_triggers_retry_and_best_draft_wins(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    llm = ScriptedLLM(["I am passionate about data. I built FastAPI services on PostgreSQL."], GOOD)
    r = write(resume, setup, llm)
    assert r.attempts == 2 and not r.cliches
    assert "passionate" in llm.prompts[1] and "remove these clichés" in llm.prompts[1]


def test_persistent_cliche_is_reported_not_hidden(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD[:1] + ["I am a team player."]))
    assert r.attempts == 3 and "team player" in r.cliches


def test_overlong_letter_is_retried_then_trimmed_but_keeps_opening_and_closing(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    filler = " ".join(["Also at Acme Corp I built FastAPI microservices on PostgreSQL."] * 60)
    llm = ScriptedLLM([GOOD[0], filler, GOOD[3]])
    r = write(resume, setup, llm)
    assert r.attempts == 3 and "too long" in llm.prompts[1]
    assert word_count(r.body) <= BODY_BUDGET and r.words <= 360
    assert r.body.endswith(GOOD[3]) and r.body.startswith("Globex's")


def test_rejected_sentences_are_fed_back_with_the_previous_draft(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    llm = ScriptedLLM(GOOD + ["I managed 10 engineers."], GOOD)
    r = write(resume, setup, llm)
    assert r.attempts == 2 and not r.removed
    p = llm.prompts[1]
    assert "I managed 10 engineers" in p and "deleted" in p
    assert "number" in p and "verb" in p  # the reasons are included
    assert "previous draft" in p and "Globex's Backend Engineer role" in p


def test_best_draft_is_kept_even_if_a_later_one_is_worse(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    worse = ["I managed 10 engineers.", "I have 12 years of experience using Terraform."]
    llm = ScriptedLLM(GOOD + ["I managed 10 engineers."], worse, worse)
    r = write(resume, setup, llm)
    assert r.attempts == 3
    assert len(r.removed) == 1 and "2M requests per day" in r.body  # the first draft, not the last


def test_tech_unknown_to_resume_and_posting_is_still_removed(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    r = write(resume, setup, ScriptedLLM(GOOD + ["I also shipped services with Haskell."]))
    assert "Haskell" not in r.text
    assert "entity" in {f.kind for _, fs in r.removed for f in fs}


# --- repair: a rejected sentence gets one verified rewrite instead of being lost ----------------

UPGRADED = "At Acme Corp I architected the rewrite that cut nightly ETL runtime from 4 hours to 50 minutes."
HONEST = "Rewriting queries at Acme Corp took our nightly ETL from 4 hours down to 50 minutes."


def _with(sentence: str) -> list[str]:
    return [GOOD[0] + " " + sentence, *GOOD[1:]]


def test_a_rejected_sentence_is_repaired_in_place_and_verified(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    llm = ScriptedLLM(_with(UPGRADED), repairs=(HONEST,))
    r = write(resume, setup, llm)
    assert r.repaired == 1 and not r.removed and r.attempts == 1
    assert HONEST in r.body and "architected" not in r.body
    assert r.body.index(HONEST) > r.body.index("2M requests per day on PostgreSQL")  # same slot
    p = llm.repair_prompts[0]
    assert UPGRADED in p and "verb" in p and "'architected'" in p  # the specific finding
    assert "EXPERIENCE" in p and "Acme Corp" in p


def test_a_dishonest_repair_is_rejected_like_any_other_sentence(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    for bad in (
        "I managed 10 engineers at Acme Corp.",  # new number and a stronger verb
        "I used Terraform at Acme Corp.",  # a skill the resume lacks
        "I am a passionate engineer who built FastAPI microservices on PostgreSQL.",  # cliche
        "",  # cannot be saved
    ):
        r = write(resume, setup, ScriptedLLM(_with(UPGRADED), repairs=(bad,)))
        assert r.repaired == 0 and len(r.removed) == 1, bad
        assert bad not in r.text or not bad


def test_repair_can_turn_a_false_claim_into_an_honest_gap(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    gap = "I haven't worked with Kafka yet, but I'm keen to learn it."
    r = write(resume, setup, ScriptedLLM(_with("I have used Kafka for years."), repairs=(gap,)))
    assert r.repaired == 1 and gap in r.body
    assert ("Kafka", gap) in r.bends


def test_a_repair_may_not_repeat_what_the_letter_already_says(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    already = "At Initech I maintained internal Django tools used by 40 support staff"
    llm = ScriptedLLM(_with(UPGRADED), repairs=(already + ".",))
    r = write(resume, setup, llm)
    assert r.repaired == 0 and len(r.removed) == 1
    assert "do not repeat" in llm.repair_prompts[0]
    assert "Before that, at Initech, I maintained" in llm.repair_prompts[0]


def test_a_repair_that_merges_facts_already_told_is_a_repeat(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    merged = (
        "At Acme Corp I built FastAPI microservices handling 2M requests per day on PostgreSQL "
        "and led a team of 3 engineers migrating batch jobs to an event-driven pipeline."
    )
    r = write(resume, setup, ScriptedLLM(_with(UPGRADED), repairs=(merged,)))
    assert r.repaired == 0 and len(r.removed) == 1


def test_repairs_are_capped_per_draft(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    many = _with(" ".join([UPGRADED] * 6))
    llm = ScriptedLLM(many, repairs=(HONEST,) * 10)
    r = write(resume, setup, llm)
    assert r.repaired <= MAX_REPAIRS and len(llm.repair_prompts) <= MAX_REPAIRS * MAX_ATTEMPTS


# --- style: the checks that push the model away from flat, generic letters ---------------------


def _plan(setup: tuple[Analysis, MatchResult, TailoredResume], resume: Resume) -> Plan:
    a, m, t = setup
    return build_plan(t, a, m, resume)


def test_style_flags_flat_letters(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    plan = _plan(setup, resume)
    flat = [[
        "I built FastAPI microservices on PostgreSQL.", "I led a team of 3 engineers.",
        "I maintained Django tools.", "I wrote a Go CLI.",
    ]]  # fmt: skip
    problems = " | ".join(style_problems(flat, plan, POSTING))
    assert "too short" in problems
    assert "start with 'I'" in problems
    assert "first paragraph should say why this role at Globex" in problems
    assert "name where the experience happened" in problems
    assert "Terraform" in problems  # the gap was never addressed
    assert style_problems([split_sentences(p) for p in GOOD], plan, POSTING) == []


def test_style_flags_pasted_bullets(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    plan = _plan(setup, resume)
    pasted = [[GOOD[0], "Built FastAPI microservices handling 2M requests per day on PostgreSQL."]]
    assert any("do not paste bullets" in p for p in style_problems(pasted, plan, POSTING))


def test_flat_first_draft_is_sent_back_with_style_feedback(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    flat = ["I built FastAPI microservices handling 2M requests per day on PostgreSQL."]
    llm = ScriptedLLM(flat, GOOD)
    r = write(resume, setup, llm)
    assert r.attempts == 2 and not r.style
    assert "too short" in llm.prompts[1] and "Acme Corp" in llm.prompts[1]


# --- plan ---------------------------------------------------------------------------------------


def test_plan_labels_facts_and_finds_bridges_and_gaps(
    resume: Resume, setup: tuple[Analysis, MatchResult, TailoredResume]
) -> None:
    plan = _plan(setup, resume)
    assert plan.gaps == ("Terraform",)
    assert [(b.target, b.have) for b in plan.bridges] == [("MySQL", "PostgreSQL")]
    wheres = {f.where for f in plan.facts}
    assert "Software Engineer at Acme Corp (2021-present)" in wheres
    assert "personal project logtail" in wheres
    assert plan.facts[0].bullet.id == "acme-1"  # the evidence for a must-have comes first
    assert plan.facts[0].bullet.tags  # the user's own tags travel with the fact
    assert max(sum(1 for f in plan.facts if f.owner == o) for o in plan.owners) <= MAX_PER_OWNER


def test_assemble_cliches_and_fit() -> None:
    assert find_cliches("I am writing to apply. A proven track record, fast-paced.") == [
        "I am writing to", "proven track record", "fast-paced",
    ]  # fmt: skip
    assert find_cliches("I was a quick learner and learn quickly.")  # a track-record claim
    assert find_cliches("I built a parser.") == []
    assert assemble("Body.", "Ann") == "Dear Hiring Team,\n\nBody.\n\nSincerely,\nAnn"
    assert assemble("B.", "Ann", "Hi.", "Bye.") == (
        "Dear Hiring Team,\n\nHi.\n\nB.\n\nBye.\n\nSincerely,\nAnn"
    )
    paras = [["Open."], ["Mid sentence."], ["a " * 400 + "b.", "Close."]]
    assert _fit([list(p) for p in paras]) == [["Open."], ["Close."]]  # the invitation survives
    paras = [["Open."], ["Keep this one.", "a " * 400 + "b."], ["Close."]]
    assert _fit([list(p) for p in paras]) == [["Open."], ["Keep this one."], ["Close."]]
