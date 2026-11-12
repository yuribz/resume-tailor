"""What a cover letter has to work with: labelled facts, strengths, bridges and honest gaps.

Pure. The old engine handed the model four bare bullets, so it could neither say *where* something
happened nor say anything true about the parts of the posting the candidate does not cover. This
builds that picture from the verified match result:

- facts: the best verified bullets, each labelled with its employer/project (so names are real);
- strengths: posting requirements that a fact demonstrably answers;
- bridges: a skill the posting wants where the resume has a *related* one (Postgres -> MySQL);
- gaps: skills the resume has nothing for, which the letter may admit and offer to learn.

Nothing here is a claim; the planned angles only say what the letter is *allowed* to say.
"""

from __future__ import annotations

from dataclasses import dataclass

from .match import skill_like, term_state
from .models import Analysis, MatchResult
from .resume_io import Bullet, Resume
from .tailor import TailoredBullet, TailoredResume

MAX_FACTS = 6
MAX_PER_OWNER = 3
MAX_STRENGTHS = 4
MAX_BRIDGES = 2
MAX_GAPS = 3


@dataclass(frozen=True)
class Fact:
    bullet: Bullet
    where: str  # "Backend Engineer at Acme Corp (2021-2024)" / "personal project Snek Compiler"
    owner: str  # employer or project name


@dataclass(frozen=True)
class Strength:
    requirement: str
    fact_index: int  # position in Plan.facts


@dataclass(frozen=True)
class Bridge:
    target: str  # what the posting wants
    have: str  # the related skill the resume does show
    fact_index: int  # -1 when the related skill is only in the skills list


@dataclass(frozen=True)
class Plan:
    facts: tuple[Fact, ...]
    strengths: tuple[Strength, ...]
    bridges: tuple[Bridge, ...]
    gaps: tuple[str, ...]  # skills to be honest about

    @property
    def owners(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(f.owner for f in self.facts))


def _span(start: str, end: str) -> str:
    a, b = start[:4], ("present" if end == "present" else end[:4])
    return f"{a}-{b}" if a and b and a != b else a or b


def _labels(t: TailoredResume) -> dict[str, tuple[str, str]]:
    """bullet id -> (where, owner)."""
    out: dict[str, tuple[str, str]] = {}
    for r in t.roles:
        e = r.entry
        when = _span(e.start, e.end)
        where = f"{e.role} at {e.company}" + (f" ({when})" if when else "")
        for b in r.bullets:
            out[b.bullet_id] = (where, e.company)
    for p in t.projects:
        for b in p.bullets:
            out[b.bullet_id] = (f"personal project {p.name}", p.name)
    return out


def _evidence_ids(match: MatchResult, wanted: str) -> list[tuple[str, str]]:
    """(bullet id, requirement text) for the strongest evidence of each requirement."""
    rows: list[tuple[int, str, str]] = []
    for m in match.matches:
        if m.status not in ("covered", "partial") or not m.evidence:
            continue
        if m.requirement.level != wanted:
            continue
        top = max(m.evidence, key=lambda e: e.score)
        rows.append((top.score, top.bullet_id, m.requirement.text))
    rows.sort(key=lambda r: -r[0])
    return [(b, t) for _, b, t in rows]


def pick_facts(
    t: TailoredResume, match: MatchResult
) -> tuple[list[TailoredBullet], dict[str, str]]:
    """Bullets that answer requirements first (musts, then nice), then the highest scoring rest,
    never more than MAX_PER_OWNER from one employer so the letter can name more than one place."""
    by_id = {b.bullet_id: b for b in t.bullets()}
    labels = _labels(t)
    order: list[str] = []
    reason: dict[str, str] = {}
    for level in ("must", "nice"):
        for bid, text in _evidence_ids(match, level):
            if bid in by_id and bid not in order:
                order.append(bid)
                reason[bid] = text
    rest = sorted((b for b in t.bullets() if b.bullet_id not in order), key=lambda b: -b.score)
    order += [b.bullet_id for b in rest]
    picked: list[TailoredBullet] = []
    count: dict[str, int] = {}
    for bid in order:
        owner = labels.get(bid, ("", bid))[1]
        if count.get(owner, 0) >= MAX_PER_OWNER:
            continue
        picked.append(by_id[bid])
        count[owner] = count.get(owner, 0) + 1
        if len(picked) >= MAX_FACTS:
            break
    return picked, reason


def build_plan(
    tailored: TailoredResume, analysis: Analysis, match: MatchResult, resume: Resume
) -> Plan:
    picked, reason = pick_facts(tailored, match)
    labels = _labels(tailored)
    def tags(bullet_id: str) -> tuple[str, ...]:  # the user's own tags ground tool names
        src = resume.bullet(bullet_id)
        return src.tags if src else ()

    facts = tuple(
        Fact(Bullet(b.bullet_id, b.text, tags(b.bullet_id)), *labels.get(b.bullet_id, ("", "")))
        for b in picked
    )
    index = {f.bullet.id: i for i, f in enumerate(facts)}
    strengths = tuple(
        Strength(text, index[bid]) for bid, text in reason.items() if bid in index
    )[:MAX_STRENGTHS]

    bridges: list[Bridge] = []
    gaps: list[str] = []
    ranked = sorted(match.matches, key=lambda m: (m.requirement.level != "must", m.requirement.id))
    for m in ranked:
        if m.status not in ("partial", "gap") or m.requirement.category != "skill":
            continue
        for term in m.requirement.terms:
            if not skill_like(term):
                continue
            state, related = term_state(term, resume)
            if state == "related" and related and len(bridges) < MAX_BRIDGES:
                ev = next((e for e in m.evidence if e.bullet_id in index), None)
                if not any(b.target == term for b in bridges):
                    bridges.append(Bridge(term, related[0], index[ev.bullet_id] if ev else -1))
            elif state == "missing" and len(gaps) < MAX_GAPS and term not in gaps:
                gaps.append(term)
    return Plan(facts, strengths, tuple(bridges), tuple(gaps))
