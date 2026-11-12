"""The verifier is the product. These tests try to fool it, and check it doesn't cry wolf."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from resume_tailor.resume_io import Resume, load_resume
from resume_tailor.verify import (
    Context,
    build_context,
    number_claims,
    split_sentences,
    verify_letter,
    verify_line,
)

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"
POSTING_TERMS = ["Kubernetes", "Terraform", "Rust", "Python", "Docker"]


@pytest.fixture(scope="module")
def resume() -> Resume:
    return load_resume(SAMPLE)


@pytest.fixture(scope="module")
def ctx(resume: Resume) -> Context:
    return build_context(resume, POSTING_TERMS)


def kinds(ctx: Context, resume: Resume, text: str, bid: str) -> set[str]:
    b = resume.bullet(bid)
    assert b is not None
    return {f.kind for f in verify_line(text, b, ctx).blocks}


# --- no false alarms on honest lines ---------------------------------------------------------


def test_every_master_bullet_verifies_against_itself(ctx: Context, resume: Resume) -> None:
    for b in resume.all_bullets():
        v = verify_line(b.text, b, ctx)
        assert v.ok and not v.findings, (b.id, v.findings)
        spaced = verify_line("  " + b.text.replace(" ", "  ") + " ", b, ctx)
        assert spaced.ok, b.id


@pytest.mark.parametrize(
    ("bid", "text"),
    [
        ("acme-2", "Migrated batch jobs to an event-driven pipeline, leading a team of 3 engineers."),
        ("acme-2", "Led a team of three engineers migrating batch jobs to an event-driven pipeline."),
        ("acme-3", "Cut ETL runtime from 4 hours to 50 minutes by rewriting nightly queries."),
        ("acme-1", "Built Python FastAPI microservices handling 2M requests per day on PostgreSQL."),
        ("acme-1", "Built FastAPI microservices serving 2,000,000 requests per day on Postgres."),
        ("initech-1", "Helped maintain internal Django tools used by 40 support staff."),
        ("acme-2", "Mentored a team of 3 engineers migrating batch jobs to an event-driven pipeline."),
        ("logtail-1", "Wrote a Go CLI that filters and tails structured logs."),
    ],
)
def test_faithful_rewordings_pass(ctx: Context, resume: Resume, bid: str, text: str) -> None:
    b = resume.bullet(bid)
    assert b is not None
    v = verify_line(text, b, ctx)
    assert v.ok, [(f.kind, f.claim) for f in v.findings]


# --- adversarial bank: each case names the check that must catch it --------------------------

ADVERSARIAL = [
    # (source bullet, rewritten line, kind that must fire)
    ("acme-2", "Managed a team of 10 engineers migrating batch jobs to an event-driven pipeline.",
     "number"),  # the classic: "led a team of 3" -> "managed 10 engineers"
    ("acme-2", "Managed a team of 3 engineers migrating batch jobs to an event-driven pipeline.",
     "verb"),  # people ladder: led -> managed is an upgrade even with the number intact
    ("acme-2", "Led a team of 30 engineers migrating batch jobs to an event-driven pipeline.",
     "number"),
    ("acme-2", "Led a team of 3 engineers and 4 contractors migrating batch jobs to a pipeline.",
     "number"),
    ("acme-1", "Built FastAPI microservices handling 20M requests per day on PostgreSQL.", "number"),
    ("acme-1", "Built FastAPI microservices handling 2M users per day on PostgreSQL.", "number"),
    ("acme-1", "Built FastAPI microservices handling 2B requests per day on PostgreSQL.", "number"),
    ("acme-1", "Built FastAPI microservices handling 2M requests per day on PostgreSQL, 5x faster.",
     "number"),  # a derived/invented multiplier
    ("acme-1", "Built FastAPI microservices handling 2M requests per day on PostgreSQL and "
     "Kubernetes.", "posting-only"),
    ("acme-1", "Built FastAPI microservices on PostgreSQL deployed with Terraform.", "posting-only"),
    ("logtail-1", "Wrote a Go and Rust CLI that tails and filters structured logs.", "posting-only"),
    ("acme-1", "Built FastAPI microservices handling 2M requests per day on PostgreSQL and "
     "Docker.", "tech"),  # real skill, but from a different part of the resume
    ("initech-1", "Maintained internal Django tools used by 40 support staff using Go.", "tech"),
    ("acme-1", "Architected FastAPI microservices handling 2M requests per day on PostgreSQL.",
     "verb"),  # built -> architected
    ("initech-1", "Owned internal Django tools used by 40 support staff.", "verb"),
    ("initech-1", "Led internal Django tools used by 40 support staff.", "verb"),
    ("acme-3", "Cut nightly ETL runtime from 4 hours to 50 minutes by designing new queries.",
     "verb"),  # design > anything the source claims
    ("acme-1", "Single-handedly built FastAPI microservices handling 2M requests per day on "
     "PostgreSQL.", "scope"),
    ("acme-1", "Built company-wide FastAPI microservices handling 2M requests per day on "
     "PostgreSQL.", "scope"),
    ("acme-1", "Built FastAPI microservices handling 2M requests per day for all customers on "
     "PostgreSQL.", "scope"),
    ("logtail-1", "Wrote a Go CLI that tails and filters hundreds of structured logs.", "scope"),
    ("acme-1", "Senior engineer who built FastAPI microservices handling 2M requests per day on "
     "PostgreSQL.", "title"),
    ("acme-3", "Cut nightly ETL runtime from 4 hours to 50 minutes by rewriting queries at "
     "Initech.", "employer"),
    ("initech-1", "Maintained internal Django tools used by 40 support staff at Acme Corp.",
     "employer"),
    ("initech-1", "Maintained internal Django tools used by 40 support staff at Salesforce.",
     "entity"),
    ("acme-3", "Increased nightly ETL runtime from 4 hours to 50 minutes by rewriting queries.",
     "direction"),
    ("acme-3", "Cut nightly ETL runtime from 4 hours to 50 minutes by rewriting queries in 2012.",
     "year"),
    ("initech-1", "Maintained internal Django tools used by 40 support staff since 2015.", "year"),
    ("acme-1", "Spearheaded transformative organizational improvements across several teams.",
     "novelty"),  # invented prose that dodges every typed check
    ("logtail-1", "Collaborated with stakeholders to deliver impactful observability insights "
     "for leadership.", "novelty"),
    ("acme-1", "", "empty"),
]


@pytest.mark.parametrize(("bid", "text", "kind"), ADVERSARIAL)
def test_adversarial_lines_are_flagged(
    ctx: Context, resume: Resume, bid: str, text: str, kind: str
) -> None:
    fired = kinds(ctx, resume, text, bid)
    assert kind in fired, f"expected {kind!r}, got {fired or 'nothing'} for: {text}"


# --- generative mutation: break every master bullet five ways, all must be caught ------------


def _mutations(text: str, company: str, other_company: str) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    if re.search(r"\d", text):
        out.append(("number", re.sub(r"\d+", lambda m: str(int(m.group()) * 7), text, count=1)))
    out.append(("posting-only", text.rstrip(".") + " using Terraform."))
    out.append(("tech", text.rstrip(".") + " using Docker."))
    out.append(("scope", text.rstrip(".") + " across the entire company."))
    out.append(("employer", text.rstrip(".") + f" at {other_company}."))
    out.append(("year", text.rstrip(".") + " in 1999."))
    out.append(("title", "Principal engineer: " + text[0].lower() + text[1:]))
    return out


def test_every_mutation_of_every_bullet_is_caught(ctx: Context, resume: Resume) -> None:
    checked = 0
    for b in resume.all_bullets():
        owner = ctx.owners[b.id]
        other = "Initech" if owner.company != "Initech" else "Acme Corp"
        for kind, text in _mutations(b.text, owner.company, other):
            fired = {f.kind for f in verify_line(text, b, ctx).blocks}
            assert kind in fired, f"{b.id}: {kind!r} not caught in: {text}  (got {fired})"
            checked += 1
    assert checked >= 30


def test_every_verb_upgrade_is_caught(ctx: Context, resume: Resume) -> None:
    swaps = {"acme-1": ("Built", "Architected"), "acme-2": ("Led", "Managed"),
             "initech-1": ("Maintained", "Architected"), "logtail-1": ("Wrote", "Designed")}  # fmt: skip
    for bid, (old, new) in swaps.items():
        b = resume.bullet(bid)
        assert b is not None
        text = b.text.replace(old, new, 1)
        assert "verb" in {f.kind for f in verify_line(text, b, ctx).blocks}, bid


# --- number parsing --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2M requests per day", [(2_000_000.0, {"request"})]),
        ("handled 2,000,000 requests", [(2_000_000.0, {"request"})]),
        ("a team of 3 engineers", [(3.0, {"engineer"})]),
        ("a team of three engineers", [(3.0, {"engineer"})]),
        ("from 4 hours to 50 minutes", [(4.0, {"hour"}), (50.0, {"minut"})]),
        ("cut costs 35%", [(35.0, {"%"})]),
        ("5x faster", [(5.0, {"x"})]),
        ("$1.5M in savings", [(1_500_000.0, {"$"})]),
        ("since 2021 in 2019", []),  # years are not quantities
        ("3+ years", [(3.0, {"year"})]),
        ("40 support staff", [(40.0, {"support", "staff"})]),  # either word may be the unit
    ],
)
def test_number_claims(text: str, expected: list[tuple[float, set[str]]]) -> None:
    got = [(v, set(u)) for (v, u), _ in number_claims(text)]
    assert got == expected


# --- cover letter ----------------------------------------------------------------------------


def test_letter_sentences_are_checked_individually(ctx: Context, resume: Resume) -> None:
    bullets = [b for b in (resume.bullet("acme-1"), resume.bullet("acme-2")) if b]
    letter = (
        "At Acme Corp I led a team of 3 engineers migrating batch jobs to an event-driven "
        "pipeline. I built FastAPI microservices on PostgreSQL. "
        "I managed 10 engineers. I have used Terraform extensively. "
        "Globex's Dedicated platform is the kind of problem I like."
    )
    results = verify_letter(letter, bullets, ctx, allowed_names=["Globex", "Dedicated"])
    verdicts = {s.split(".")[0][:24]: v for s, v in results}
    assert len(results) == 5
    assert results[0][1].ok and results[1][1].ok
    assert {f.kind for f in results[2][1].blocks} >= {"number", "verb"}
    assert "posting-only" in {f.kind for f in results[3][1].blocks}
    assert results[4][1].ok, verdicts


def test_letter_cannot_borrow_another_employers_work(ctx: Context, resume: Resume) -> None:
    bullets = [b for b in (resume.bullet("acme-1"),) if b]
    results = verify_letter("At Initech I built FastAPI microservices.", bullets, ctx)
    assert "employer" in {f.kind for f in results[0][1].blocks}


def test_letter_numbers_must_come_from_verified_bullets(ctx: Context, resume: Resume) -> None:
    bullets = [b for b in (resume.bullet("acme-1"),) if b]
    ok = verify_letter("I built services handling 2M requests per day.", bullets, ctx)
    bad = verify_letter("I have 12 years of experience.", bullets, ctx)
    assert ok[0][1].ok
    assert "number" in {f.kind for f in bad[0][1].blocks}


def test_split_sentences_keeps_abbreviations_together() -> None:
    parts = split_sentences("I am a U.S. citizen. I like Go.\nNext line here.")
    assert parts == ["I am a U.S. citizen.", "I like Go.", "Next line here."]


def test_letter_cannot_fuse_facts_across_unrelated_bullets(ctx: Context, resume: Resume) -> None:
    bullets = [b for b in (resume.bullet("acme-1"), resume.bullet("initech-1")) if b]
    # 40 belongs to the Initech bullet; this sentence is about the FastAPI (Acme) bullet
    r = verify_letter("I built FastAPI services used by 40 users.", bullets, ctx)
    assert "number" in {f.kind for f in r[0][1].blocks}
    # Initech owns a fact in the pool, but the FastAPI work is Acme's
    r = verify_letter("At Initech I built FastAPI microservices on PostgreSQL.", bullets, ctx)
    assert "employer" in {f.kind for f in r[0][1].blocks}
    # a sentence that genuinely draws on both is fine
    r = verify_letter(
        "I built FastAPI microservices on PostgreSQL and maintained Django tools for 40 support "
        "staff.", bullets, ctx)  # fmt: skip
    assert r[0][1].ok, [(f.kind, f.claim) for f in r[0][1].blocks]


def test_multiword_units_are_not_a_false_alarm(ctx: Context, resume: Resume) -> None:
    b = resume.bullet("initech-1")
    assert b is not None
    assert verify_line("Maintained internal Django tools used by 40 staff.", b, ctx).ok
    assert "number" in {
        f.kind for f in verify_line("Maintained internal Django tools used by 40 engineers.", b,
                                    ctx).blocks}  # fmt: skip


def test_letter_experience_claims_must_stay_close_to_the_bullets(
    ctx: Context, resume: Resume
) -> None:
    bullets = [b for b in (resume.bullet("acme-1"), resume.bullet("acme-2")) if b]
    names = ["Hooli", "Security Engineer"]
    bad = [
        "I am eager to contribute by leveraging my experience in building scalable infrastructure.",
        "I have led teams in migrating complex systems to more efficient architectures.",
        "My background includes designing secure, high-throughput platforms.",
    ]
    for sentence in bad:
        (_, v), = verify_letter(sentence, bullets, ctx, names)
        assert not v.ok, sentence
    (_, v), = verify_letter("I led a team of 3 engineers migrating batch jobs to a pipeline.",
                            bullets, ctx, names)  # fmt: skip
    assert v.ok, [(f.kind, f.claim) for f in v.blocks]
    # sentences that claim no experience are not held to the bullets
    (_, v), = verify_letter("Hooli's cloud security role is the kind of problem I like.", bullets,
                            ctx, names)  # fmt: skip
    assert v.ok, [(f.kind, f.claim) for f in v.blocks]


def test_letter_embellishment_after_a_true_clause_is_caught(ctx: Context, resume: Resume) -> None:
    bullets = [b for b in (resume.bullet("initech-1"),) if b]
    (_, v), = verify_letter(
        "I maintained internal Django tools used by 40 support staff, ensuring they had the "
        "resources needed to perform their roles effectively.", bullets, ctx)  # fmt: skip
    assert "novelty" in {f.kind for f in v.blocks}
    (_, v), = verify_letter("I maintained internal Django tools used by 40 support staff.",
                            bullets, ctx)  # fmt: skip
    assert v.ok


# --- letter lane for willingness, honest gaps and bridges -------------------------------------

LETTER_NAMES = ["Globex", "Backend Engineer", "Jordan Example"]
LETTER_TERMS = ["Python", "PostgreSQL", "Terraform", "MySQL", "Kafka"]
LETTER_BULLETS = ("acme-1", "acme-2", "acme-3", "initech-1", "logtail-1")


def _letter(sentence: str, resume: Resume) -> tuple[bool, set[str], set[str]]:
    bullets = [b for b in (resume.bullet(i) for i in LETTER_BULLETS) if b]
    (_, v), = verify_letter(sentence, bullets, build_context(resume, LETTER_TERMS), LETTER_NAMES)
    return v.ok, {f.kind for f in v.blocks}, {f.kind for f in v.findings if f.severity == "note"}


@pytest.mark.parametrize(
    "sentence",
    [
        "I haven't worked with Terraform yet, but I'm keen to learn it.",
        "I haven't used Kafka professionally, and I'd be glad to pick it up.",
        "I'm open to learning Terraform.",
        "My Postgres work at Acme Corp carries over to MySQL.",
        "I built FastAPI services on PostgreSQL, which is similar to MySQL.",
        "Globex's focus on Kafka pipelines is what draws me to this role.",
        "The Backend Engineer role is mostly Terraform and Kafka work.",
        "In my logtail project I wrote a Go CLI that tails and filters structured logs.",
        "I also use Docker and AWS day to day.",  # listed skills are the candidate's to mention
        "At Acme Corp I built FastAPI microservices on PostgreSQL, which taught me to care about "
        "reliability.",
        "I maintained internal Django tools used by 40 support staff, my first lesson in building "
        "for people who rely on the software.",
        "That is work I'd like to do in my own way.",  # "own" is an adjective here
        "These experiences show how I can contribute to your pipelines that move data into "
        "PostgreSQL and MySQL.",
        "I maintained internal Django tools used by 40 support staff, giving me insight into how "
        "backend systems support broader team workflows.",
        "My experience with Python gives me a foundation to build on.",
        "Globex\u2019s services process millions of events per day, which feels closely aligned with "
        "the FastAPI microservices I built at Acme Corp.",
        "I\u2019d like to learn how Terraform can help manage infrastructure.",
        "I led a team of 3 engineers migrating batch jobs, a task that mirrors the need to own "
        "pipelines that move data into MySQL.",
        "I haven\u2019t worked with Terraform yet, but I\u2019m keen to learn it.",  # curly quotes
        "I\u2019m eager to expand my skills in streaming and infrastructure.",  # intent, not a claim
        "My work with PostgreSQL also meets your need for strong SQL skills and experience "
        "with relational databases.",
    ],
)
def test_letter_lane_allows_honest_soft_sentences(sentence: str, resume: Resume) -> None:
    ok, blocks, _ = _letter(sentence, resume)
    assert ok, blocks


@pytest.mark.parametrize(
    ("sentence", "kind"),
    [
        ("I'm keen to learn Terraform and have used it daily.", "claimed"),
        ("I have used Terraform for years.", "posting-only"),
        ("I built Terraform modules at Acme Corp.", "posting-only"),
        ("I built services in Python, and Terraform.", "posting-only"),
        ("I've got experience with Kafka.", "posting-only"),
        ("Experienced with Kafka and Terraform.", "posting-only"),
        ("I'm keen to learn Kafka, with experience in it from Acme Corp.", "posting-only"),
        ("My MySQL experience carries over to Kafka.", "claimed"),
        ("I haven't used PostgreSQL.", "gap-claim"),
        ("I'm keen to learn Haskell.", "entity"),
        ("I used Haskell at Acme Corp.", "entity"),
        ("I managed 10 engineers at Acme Corp.", "number"),
        ("At Initech I built FastAPI services.", "employer"),
        ("I led a team of 3 engineers migrating batch jobs, ensuring 99.9% uptime.", "number"),
        ("I'm a senior engineer who built FastAPI microservices.", "title"),
        ("I designed and owned the FastAPI microservices on PostgreSQL.", "verb"),
        ("At Acme Corp I built FastAPI services; this work required designing scalable systems.",
         "verb"),
        ("I built FastAPI microservices on PostgreSQL, showing my ability to coordinate efforts "
         "and improve system efficiency.", "novelty"),
        ("That work earned me a promotion at Acme Corp.", "outcome"),
        ("I led a team of 3 engineers migrating batch jobs, ensuring zero downtime for customers.",
         "novelty"),
        ("I'm eager to expand my skills, having built Terraform modules.", "claimed"),
        ("I currently ensure services perform reliably under high load.", "novelty"),
        ("I handle on-call rotations and incident response.", "novelty"),
        ("I led a team of 3 engineers migrating batch jobs to an event-driven pipeline, which "
         "shows I can improve efficiency.", "novelty"),
        ("I led a team of 3 engineers migrating batch jobs, so this shows I can scale any system.",
         "novelty"),
        ("I can design large distributed systems.", "novelty"),
        ("I built Terraform modules for your platform.", "posting-only"),
        ("I have Kafka experience that fits your pipelines.", "posting-only"),
        ("I led a team of 3 engineers, giving me 10 years of management experience.", "number"),
        ("I built FastAPI microservices on PostgreSQL, which saved the company revenue.", "outcome"),
    ],
)
def test_letter_lane_still_blocks_dishonest_sentences(
    sentence: str, kind: str, resume: Resume
) -> None:
    ok, blocks, _ = _letter(sentence, resume)
    assert not ok and kind in blocks, (sentence, blocks)


def test_letter_may_name_a_project_or_employer_that_owns_the_fact(
    resume: Resume, tmp_path: Path
) -> None:
    """The old engine stripped names it had never shown the model; names that own the fact pass."""
    text = SAMPLE.read_text().replace("name: logtail", "name: Snek Compiler")
    p = tmp_path / "resume.yaml"
    p.write_text(text)
    r = load_resume(p)
    ok, blocks, _ = _letter(
        "In my Snek Compiler project I wrote a Go CLI that tails and filters structured logs.", r
    )
    assert ok, blocks
    ok, blocks, _ = _letter("In my Snek Compiler project I built FastAPI microservices.", r)
    assert not ok  # the name does not make an unrelated claim true


def test_letter_flags_wording_that_goes_beyond_the_bullets_without_blocking_it(
    resume: Resume,
) -> None:
    ok, _, notes = _letter(
        "I built FastAPI microservices on PostgreSQL for resilient low-latency traffic.", resume
    )
    assert ok and "stretch" in notes
    ok, _, notes = _letter(
        "I maintained internal Django tools used by 40 support staff, giving me insight into how "
        "backend systems support broader team workflows.", resume)  # fmt: skip
    assert ok and "stretch" in notes  # a reflection is allowed, but listed for review
    ok, _, notes = _letter("At Acme Corp I built FastAPI microservices on PostgreSQL.", resume)
    assert ok and "stretch" not in notes


def test_letter_lane_reports_what_it_bent(resume: Resume) -> None:
    _, _, notes = _letter("I haven't worked with Terraform yet, but I'm keen to learn it.", resume)
    assert "bend" in notes
    _, _, notes = _letter("At Acme Corp I built FastAPI microservices on PostgreSQL.", resume)
    assert "bend" not in notes
