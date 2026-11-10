"""Step 3: select, order and (optionally) rephrase bullets. Every rewrite goes through verify.

Select-only is the default: bullets are chosen and ordered but their wording is the master's.
With rephrase on, a rewrite that fails verification is NOT used; the original bullet stays and
the rejected proposal is kept for the review step. `accepted` lets the user override that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .llm import LLM
from .match import index_for, skill_like
from .models import Analysis, MatchResult
from .resume_io import (
    Bullet,
    Certification,
    Contact,
    Education,
    Experience,
    Project,
    Resume,
    SkillGroup,
)
from .terms import AliasIndex, contains
from .verify import Context, Finding, build_context, verify_line

PER_ROLE_RECENT = 4
PER_ROLE_OTHER = 3
MIN_PER_ROLE = 2
MAX_BULLETS = 14
MAX_PROJECTS = 2


@dataclass(frozen=True)
class TailoredBullet:
    bullet_id: str
    text: str  # what goes into the resume
    original: str
    status: str  # verbatim | rephrased | accepted | rejected-rewrite
    score: int = 0
    proposal: str = ""  # the model's rewrite when it was rejected (or accepted over a block)
    findings: tuple[Finding, ...] = ()


@dataclass(frozen=True)
class TailoredRole:
    entry: Experience
    bullets: tuple[TailoredBullet, ...]


@dataclass(frozen=True)
class TailoredProject:
    id: str
    name: str
    link: str
    bullets: tuple[TailoredBullet, ...]


@dataclass(frozen=True)
class TailoredResume:
    contact: Contact
    summary: str
    skills: tuple[SkillGroup, ...]
    roles: tuple[TailoredRole, ...]
    projects: tuple[TailoredProject, ...]
    education: tuple[Education, ...]
    certifications: tuple[Certification, ...]

    def bullets(self) -> list[TailoredBullet]:
        return [b for r in self.roles for b in r.bullets] + [
            b for p in self.projects for b in p.bullets
        ]

    def flagged(self) -> list[TailoredBullet]:
        """Bullets where the model's rewrite was blocked (or accepted over a block)."""
        return [b for b in self.bullets() if b.status in ("rejected-rewrite", "accepted")]


# --- scoring & selection (pure) ---------------------------------------------------------------


def bullet_scores(match: MatchResult, analysis: Analysis, resume: Resume) -> dict[str, int]:
    """Relevance of each bullet from verified match evidence. LLM suggestions never count."""
    scores = {b.id: 0 for b in resume.all_bullets()}
    for m in match.matches:
        weight = 2 if m.requirement.level == "must" else 1
        for e in m.evidence:
            scores[e.bullet_id] += weight * e.score
    for b in resume.all_bullets():
        hits = sum(1 for k in analysis.keywords if contains(b.text, k) or k.lower() in b.tags)
        scores[b.id] += min(hits, 3)
    return scores


def _pick(bullets: tuple[Bullet, ...], scores: dict[str, int], limit: int) -> list[Bullet]:
    order = {b.id: i for i, b in enumerate(bullets)}
    ranked = sorted(bullets, key=lambda b: (-scores[b.id], order[b.id]))
    chosen = [b for b in ranked if scores[b.id] > 0][:limit]
    for b in bullets:  # pad with the master's own order so a role never vanishes or goes bare
        if len(chosen) >= min(MIN_PER_ROLE, len(bullets)):
            break
        if b not in chosen:
            chosen.append(b)
    return sorted(chosen, key=lambda b: (-scores[b.id], order[b.id]))


def select(resume: Resume, scores: dict[str, int]) -> dict[str, list[Bullet]]:
    """Bullet ids per entry id (roles, then projects), trimmed to the global cap."""
    picked: dict[str, list[Bullet]] = {}
    for i, e in enumerate(resume.experience):
        picked[e.id] = _pick(e.bullets, scores, PER_ROLE_RECENT if i == 0 else PER_ROLE_OTHER)
    total = sum(len(v) for v in picked.values())
    while total > MAX_BULLETS:  # drop the weakest bullet from any role that has more than one
        candidates = [(scores[b.id], eid, b) for eid, bs in picked.items() if len(bs) > 1
                      for b in bs[-1:]]  # fmt: skip
        if not candidates:
            break
        _, eid, b = min(candidates, key=lambda c: c[0])
        picked[eid].remove(b)
        total -= 1
    return picked


def order_skills(
    groups: tuple[SkillGroup, ...], terms: list[str], idx: AliasIndex
) -> tuple[SkillGroup, ...]:
    """Move skills the posting asked for to the front. Never adds or drops a skill."""
    wanted = {f.casefold() for t in terms for f in idx.same_forms(t)}

    def hit(item: str) -> bool:
        return item.casefold() in wanted or any(contains(item, f) for f in wanted)

    ordered = []
    for g in groups:
        items = tuple(sorted(g.items, key=lambda i: not hit(i)))  # stable
        ordered.append((sum(hit(i) for i in g.items), SkillGroup(g.group, items)))
    ordered.sort(key=lambda t: -t[0])  # stable: equal groups keep the master's order
    return tuple(g for _, g in ordered)


# --- rephrase (LLM, then verified) ------------------------------------------------------------

REPHRASE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}
REPHRASE_SYSTEM = """You lightly reword one resume bullet so it uses a job posting's vocabulary,
ONLY where the meaning is exactly the same. Hard rules:
- Keep every number and unit exactly. Never add numbers, percentages or timeframes.
- Keep every technology, tool, employer and name exactly (spelling variants are fine).
- Never add a skill, tool or responsibility. Never make the person's role bigger: keep the verb's
  strength ("led" stays "led", "helped" stays "helped").
- Do not merge in anything from outside this bullet.
- One sentence. If no rewording is warranted, return the bullet unchanged."""


def rephrase_prompt(bullet: Bullet, vocabulary: list[str]) -> str:
    vocab = ", ".join(vocabulary) if vocabulary else "(none)"
    return (
        f"Resume bullet:\n{bullet.text}\n\n"
        f"Posting vocabulary you may adopt only if it means the same thing: {vocab}"
    )


def _vocabulary(bullet: Bullet, match: MatchResult) -> list[str]:
    """Posting terms this bullet already supports: the only words worth borrowing."""
    out: list[str] = []
    for m in match.matches:
        if any(e.bullet_id == bullet.id for e in m.evidence):
            out += [t for t in m.requirement.terms if skill_like(t)]
    return list(dict.fromkeys(out))


def _tailor_bullet(
    b: Bullet,
    score: int,
    match: MatchResult,
    ctx: Context,
    llm: LLM | None,
    accepted: frozenset[str],
) -> TailoredBullet:
    if llm is None:
        return TailoredBullet(b.id, b.text, b.text, "verbatim", score)
    data = llm.chat_json(
        REPHRASE_SYSTEM,
        rephrase_prompt(b, _vocabulary(b, match)),
        REPHRASE_SCHEMA,
        label=f"rephrase {b.id}",
    )
    proposal = " ".join(str(data.get("text", "")).split())
    if not proposal or proposal == " ".join(b.text.split()):
        return TailoredBullet(b.id, b.text, b.text, "verbatim", score)
    verdict = verify_line(proposal, b, ctx)
    if verdict.ok:
        return TailoredBullet(b.id, proposal, b.text, "rephrased", score, findings=verdict.findings)
    if b.id in accepted:
        return TailoredBullet(
            b.id, proposal, b.text, "accepted", score, proposal, verdict.findings
        )
    return TailoredBullet(
        b.id, b.text, b.text, "rejected-rewrite", score, proposal, verdict.findings
    )


def posting_terms(analysis: Analysis) -> list[str]:
    return [t for r in analysis.requirements for t in r.terms if skill_like(t)]


def tailor(
    resume: Resume,
    analysis: Analysis,
    match: MatchResult,
    llm: LLM | None = None,
    accepted: frozenset[str] = frozenset(),
) -> TailoredResume:
    """Build the tailored resume. `llm=None` means select-only (the default, zero rewrite risk)."""
    ctx = build_context(resume, posting_terms(analysis))
    scores = bullet_scores(match, analysis, resume)
    picked = select(resume, scores)

    def run(bs: list[Bullet]) -> tuple[TailoredBullet, ...]:
        return tuple(_tailor_bullet(b, scores[b.id], match, ctx, llm, accepted) for b in bs)

    roles = tuple(TailoredRole(e, run(picked[e.id])) for e in resume.experience)
    projects = []
    def best(p: Project) -> int:
        return max((scores[b.id] for b in p.bullets), default=0)

    ranked = sorted(resume.projects, key=lambda p: -best(p))
    for p in ranked[:MAX_PROJECTS]:
        chosen = [b for b in p.bullets if scores[b.id] > 0][:2]
        if chosen:
            projects.append(TailoredProject(p.id, p.name, p.link, run(chosen)))
    return TailoredResume(
        contact=resume.contact,
        summary=resume.summary,
        skills=order_skills(resume.skills, posting_terms(analysis), index_for(resume)),
        roles=roles,
        projects=tuple(projects),
        education=resume.education,
        certifications=resume.certifications,
    )


def plain_text(t: TailoredResume) -> str:
    """Single-column plain rendering for the terminal preview (Phase 4 adds md/pdf)."""
    c = t.contact
    lines = [c.name.upper(), " | ".join(x for x in (c.location, c.email, c.phone, *c.links) if x)]
    if t.summary:
        lines += ["", "SUMMARY", t.summary]
    lines += ["", "SKILLS"] + [f"{g.group}: {', '.join(g.items)}" for g in t.skills]
    lines += ["", "EXPERIENCE"]
    for r in t.roles:
        e = r.entry
        lines.append(f"{e.role}, {e.company}  ({e.start} - {e.end})")
        lines += [f"- {b.text}" for b in r.bullets]
    if t.projects:
        lines += ["", "PROJECTS"]
        for p in t.projects:
            lines.append(p.name + (f"  ({p.link})" if p.link else ""))
            lines += [f"- {b.text}" for b in p.bullets]
    if t.education:
        lines += ["", "EDUCATION"]
        lines += [f"{e.degree}, {e.school}  ({e.start} - {e.end})" for e in t.education]
    if t.certifications:
        lines += ["", "CERTIFICATIONS"]
        lines += [f"{c.name}, {c.issuer}  ({c.date})" for c in t.certifications]
    return "\n".join(lines)
