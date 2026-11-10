"""Step 2: requirements vs master resume. Deterministic; the LLM may only *suggest* for gaps."""

from __future__ import annotations

import re
from dataclasses import replace
from datetime import date

from .llm import LLM
from .models import (
    Analysis,
    Evidence,
    MatchResult,
    Requirement,
    RequirementMatch,
    Suggestion,
)
from .resume_io import Resume
from .terms import AliasIndex, build_index, contains, norm

TAG, TEXT, RELATED = 3, 2, 1
MAX_EVIDENCE = 3
JUDGMENT_CATEGORIES = ("clearance", "citizenship", "education", "other")


def index_for(resume: Resume) -> AliasIndex:
    return build_index((a.kind, a.terms) for a in resume.aliases)


def _bullet_scan(
    resume: Resume, forms: list[str], term: str, *, related: bool
) -> list[Evidence]:
    out: list[Evidence] = []
    for b in resume.all_bullets():
        best: Evidence | None = None
        for f in forms:
            alias = norm(f) != norm(term)
            if any(norm(t) == norm(f) or contains(t, f) for t in b.tags):
                hit = Evidence(b.id, RELATED if related else TAG, "related" if related else "tag",
                               f, alias)  # fmt: skip
            elif contains(b.text, f):
                hit = Evidence(b.id, RELATED if related else TEXT, "related" if related else "text",
                               f, alias)  # fmt: skip
            else:
                continue
            if best is None or hit.score > best.score:
                best = hit
        if best:
            out.append(best)
    return out


def _skill_hits(resume: Resume, forms: list[str]) -> list[str]:
    return [
        item
        for g in resume.skills
        for item in g.items
        if any(norm(item) == norm(f) or contains(item, f) for f in forms)
    ]


# --- years of experience (estimate from dated roles that actually show the skill) ----------


def _month_index(value: str, *, end: bool, today: date) -> int:
    if value == "present":
        return today.year * 12 + today.month - 1
    year = int(value[:4])
    month = int(value[5:7]) if len(value) >= 7 else (12 if end else 1)
    return year * 12 + month - 1


def estimate_years(resume: Resume, bullet_ids: set[str], today: date) -> float:
    """Union of months for roles holding at least one of the given bullets."""
    spans = sorted(
        (_month_index(e.start, end=False, today=today), _month_index(e.end, end=True, today=today))
        for e in resume.experience
        if any(b.id in bullet_ids for b in e.bullets)
    )
    months = 0
    cur_s = cur_e = -1
    for s, e in spans:
        if cur_e < s:
            months += cur_e - cur_s + 1 if cur_e >= 0 else 0
            cur_s, cur_e = s, e
        else:
            cur_e = max(cur_e, e)
    months += cur_e - cur_s + 1 if cur_e >= 0 else 0
    return months / 12


# --- matching ------------------------------------------------------------------------------


def match_requirement(
    req: Requirement, resume: Resume, idx: AliasIndex, today: date
) -> RequirementMatch:
    if not req.terms:
        note = {
            "clearance": "deal-breaker: confirm you can meet this",
            "citizenship": "deal-breaker: confirm you can meet this",
        }.get(req.category, "no skill to match automatically; your judgment")
        return RequirementMatch(req, "review", notes=(note,))

    same: list[Evidence] = []
    related: list[Evidence] = []
    skills: list[str] = []
    related_skills: list[str] = []
    for term in req.terms:
        forms = idx.same_forms(term)
        same += _bullet_scan(resume, forms, term, related=False)
        skills += _skill_hits(resume, forms)
        rforms = idx.related_forms(term)
        if rforms:
            related += _bullet_scan(resume, rforms, term, related=True)
            related_skills += _skill_hits(resume, rforms)

    def best(evs: list[Evidence]) -> tuple[Evidence, ...]:
        by_id: dict[str, Evidence] = {}
        for e in evs:
            if e.bullet_id not in by_id or e.score > by_id[e.bullet_id].score:
                by_id[e.bullet_id] = e
        ordered = sorted(by_id.values(), key=lambda e: -e.score)  # stable: resume order on ties
        return tuple(ordered[:MAX_EVIDENCE])

    notes: list[str] = []
    skills_t = tuple(dict.fromkeys(skills))
    if same:
        status, evidence = "covered", best(same)
        if req.years:
            est = estimate_years(resume, {e.bullet_id for e in same}, today)
            if est < req.years:
                status = "partial"
                notes.append(
                    f"estimate {est:.1f} yrs shown in dated roles vs {req.years}+ required - check"
                )
            else:
                notes.append(f"estimate {est:.1f} yrs vs {req.years}+ required - check")
    elif skills_t:
        status, evidence = "partial", ()
        notes.append("listed under skills but no bullet demonstrates it")
    elif related or related_skills:
        status, evidence = "partial", best(related)
        rel = ", ".join(dict.fromkeys([e.matched for e in related] + related_skills))
        notes.append(f"only related experience ({rel}), not the same skill")
    else:
        status, evidence = "gap", ()
    if any(e.alias for e in evidence):
        notes.append("matched via alias: " + ", ".join(
            dict.fromkeys(f"{e.matched}" for e in evidence if e.alias)))  # fmt: skip
    return RequirementMatch(req, status, evidence, skills_t, tuple(notes))


def match_all(analysis: Analysis, resume: Resume, today: date) -> MatchResult:
    idx = index_for(resume)
    return MatchResult(
        tuple(match_requirement(r, resume, idx, today) for r in analysis.requirements)
    )


# --- LLM suggestions for gaps (advisory) ---------------------------------------------------

_STOP = frozenset(
    "the and for with that this you your our are will have has from into over using use "
    "work working experience years year strong ability skills knowledge etc such per".split()
)

SUGGEST_SCHEMA = {
    "type": "object",
    "properties": {"supports": {"type": "boolean"}, "reason": {"type": "string"}},
    "required": ["supports", "reason"],
}
SUGGEST_SYSTEM = (
    "You judge whether one resume bullet demonstrates a job requirement. Answer supports=true "
    "ONLY if the bullet itself states the same skill or activity. Do not stretch, infer or "
    "assume. If unsure, answer false. Reason: one short sentence quoting the bullet's words."
)


def _tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[a-z][a-z0-9+#.-]{2,}", text.lower()) if t not in _STOP}


def shortlist(req: Requirement, resume: Resume, limit: int = 3) -> list[str]:
    want = _tokens(req.text) | _tokens(" ".join(req.terms))
    scored = []
    for b in resume.all_bullets():
        overlap = len(want & (_tokens(b.text) | _tokens(" ".join(b.tags))))
        if overlap:
            scored.append((overlap, b.id))
    scored.sort(key=lambda x: -x[0])
    return [bid for _, bid in scored[:limit]]


def suggest_for_gaps(result: MatchResult, resume: Resume, llm: LLM) -> MatchResult:
    """Ask the model about shortlisted bullets for gaps. Status never changes."""
    out = []
    for m in result.matches:
        if m.status != "gap":
            out.append(m)
            continue
        found: list[Suggestion] = []
        for bid in shortlist(m.requirement, resume):
            bullet = resume.bullet(bid)
            if bullet is None:
                continue
            user = f"Requirement: {m.requirement.text}\nResume bullet: {bullet.text}"
            label = f"suggest {m.requirement.id}"
            data = llm.chat_json(SUGGEST_SYSTEM, user, SUGGEST_SCHEMA, label=label)
            if data.get("supports") is True:
                found.append(Suggestion(bid, str(data.get("reason", "")).strip()))
        out.append(replace(m, suggestions=tuple(found)))
    return MatchResult(tuple(out))


# --- terminal rendering --------------------------------------------------------------------

_LABEL = {"covered": "COVERED", "partial": "PARTIAL", "gap": "GAP    ", "review": "REVIEW "}


def render_text(result: MatchResult, resume: Resume) -> str:
    lines = []
    for m in result.matches:
        r = m.requirement
        lines.append(f"[{_LABEL[m.status]}] {r.id} ({r.level}) {r.text}")
        for e in m.evidence:
            b = resume.bullet(e.bullet_id)
            lines.append(f"    - {e.bullet_id} [{e.via}: {e.matched}] {b.text if b else ''}")
        if m.skills:
            lines.append(f"    - skills: {', '.join(m.skills)}")
        for n in m.notes:
            lines.append(f"    ! {n}")
        for s in m.suggestions:
            b = resume.bullet(s.bullet_id)
            lines.append(f"    ? suggested (unverified) {s.bullet_id}: {s.reason}")
            if b:
                lines.append(f"      {b.text}")
    counts = {s: len(result.by_status(s)) for s in ("covered", "partial", "gap", "review")}
    lines.append("")
    lines.append("  ".join(f"{k}: {v}" for k, v in counts.items()))
    return "\n".join(lines)
