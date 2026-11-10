"""Step 1: posting -> structured requirements. Everything but `analyze` is pure."""

from __future__ import annotations

import re
from typing import Any

from .llm import LLM
from .models import Analysis, Requirement

LEVELS = ("must", "nice")
CATEGORIES = ("skill", "experience", "education", "clearance", "citizenship", "other")
SENIORITIES = ("intern", "junior", "mid", "senior", "staff", "principal", "manager", "unknown")

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "seniority": {"type": "string", "enum": list(SENIORITIES)},
        "responsibilities": {"type": "array", "items": {"type": "string"}},
        "keywords": {"type": "array", "items": {"type": "string"}},
        "requirements": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "quote": {"type": "string"},
                    "level": {"type": "string", "enum": list(LEVELS)},
                    "category": {"type": "string", "enum": list(CATEGORIES)},
                    "terms": {"type": "array", "items": {"type": "string"}},
                    "years": {"type": "integer"},
                    "alternatives": {"type": "boolean"},
                },
                "required": [
                    "text", "quote", "level", "category", "terms", "years", "alternatives",
                ],
            },
        },
    },
    "required": ["seniority", "responsibilities", "keywords", "requirements"],
}

SYSTEM = """You extract structured facts from a job posting. Rules:
- Only report what the posting explicitly says. Never infer or add requirements.
- One requirement per distinct skill or qualification. Split "Python and PostgreSQL" into two.
- "quote" must be copied exactly, character for character, from the posting.
- level: "must" for required/must/you have/X+ years; "nice" for preferred/bonus/plus.
- category "skill" for technologies, tools, languages, methods; "experience" for general
  experience such as "5 years building software".
- "terms": ONLY names of technologies, tools, languages or standard methods (1-3 words, like
  "Terraform", "AI tooling", "code review"); never descriptions or sentences. One entry per
  distinct technology/skill named in the requirement ("Python (Flask) and
  Terraform" -> ["Python", "Flask", "Terraform"]). Do not add synonyms. Empty list when the
  requirement names no specific technology.
- "alternatives": true only when the posting offers interchangeable options ("AWS, GCP or
  Azure", "such as", "e.g."); false when all the terms are needed.
- "years": the number of years only if the posting states one for this requirement, else 0.
- At most 25 requirements; keep the most important. Respond with JSON only."""


# --- pure helpers -------------------------------------------------------------------------

_PRIORITY = re.compile(
    r"require|qualif|experience|responsib|you will|you have|must|years|skills|"
    r"preferred|bonus|nice to have|about the (role|job)|what you",
    re.I,
)


def fit_description(text: str, max_chars: int) -> str:
    """Trim to the budget, dropping low-signal paragraphs first and keeping original order."""
    if len(text) <= max_chars:
        return text
    paras = [p for p in re.split(r"\n\s*\n", text) if p.strip()]
    ranked = sorted(range(len(paras)), key=lambda i: (not _PRIORITY.search(paras[i]), i))
    keep: set[int] = set()
    used = 0
    for i in ranked:
        cost = len(paras[i]) + 2
        if used + cost > max_chars:
            continue
        keep.add(i)
        used += cost
    if not keep:  # a single enormous paragraph: hard cut
        return text[:max_chars]
    return "\n\n".join(paras[i] for i in sorted(keep))


def description_budget(num_ctx: int) -> int:
    """Characters of posting we can afford, leaving room for instructions and the answer."""
    return max(2000, (num_ctx - 1500) * 3)


_DEAL_BREAKERS = (
    r"\b(top secret|ts\s*/\s*sci|secret clearance|security clearance|active clearance|"
    r"clearance (is )?required|polygraph)\b",
    r"\b(u\.?s\.? citizens?(hip)?|citizenship (is )?required|united states citizens?|"
    r"u\.?s\.? persons?|green card)\b",
    r"\b(no|not|unable to|cannot|can't|do not|does not|will not)\b[^.\n]{0,40}\bsponsor(ship)?\b",
    r"\bsponsorship (is )?not (available|offered|provided)\b",
    r"\b(ITAR|export control)",
)
_DEAL_RE = [re.compile(p, re.I) for p in _DEAL_BREAKERS]


def find_deal_breakers(text: str) -> tuple[str, ...]:
    """Sentences mentioning clearance / citizenship / sponsorship limits. Never LLM-dependent."""
    found: list[str] = []
    # split only after a lowercase/digit/paren + punctuation, so "U.S. citizen" stays whole
    for sentence in re.split(r"(?<=[a-z0-9)][.!?])\s+|\n+", text):
        s = sentence.strip(" -*\t")
        if s and any(r.search(s) for r in _DEAL_RE) and s not in found:
            found.append(s[:240])
    return tuple(found)


def _canon(s: str) -> str:
    s = s.translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"'})
    s = s.replace("–", "-").replace("—", "-").replace("\xa0", " ")
    return re.sub(r"\s+", " ", s).strip().casefold()


def quote_in(quote: str, text: str) -> bool:
    q = _canon(quote)
    return len(q) >= 8 and q in _canon(text)


_ALT_WORDS = re.compile(r"\bor\b|/|\bsuch as\b|\be\.g\.|\beither\b|\bsimilar\b|\band/or\b", re.I)


def _strs(v: object) -> tuple[str, ...]:
    if not isinstance(v, list):
        return ()
    return tuple(x.strip() for x in v if isinstance(x, str) and x.strip())


def parse_analysis(data: dict[str, Any], posting_text: str) -> Analysis:
    """Validate model output against the real posting. Unquotable requirements are dropped."""
    kept: list[Requirement] = []
    dropped: list[str] = []
    seen: set[str] = set()
    raw = data.get("requirements")
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict):
            continue
        text = str(item.get("text", "")).strip()
        quote = str(item.get("quote", "")).strip()
        if not text:
            continue
        if not quote_in(quote, posting_text):
            dropped.append(text)
            continue
        key = _canon(text)
        if key in seen:
            continue
        seen.add(key)
        level = item.get("level")
        category = item.get("category")
        years = item.get("years")
        kept.append(
            Requirement(
                id=f"r{len(kept) + 1}",
                text=text,
                quote=quote,
                level=level if level in LEVELS else "must",
                category=category if category in CATEGORIES else "other",
                terms=_strs(item.get("terms")),
                years=years if isinstance(years, int) and 0 < years < 50 else 0,
                # the model may claim alternatives only if the quote really offers options
                alternatives=item.get("alternatives") is True and bool(_ALT_WORDS.search(quote)),
            )
        )
    sen = data.get("seniority")
    return Analysis(
        seniority=sen if sen in SENIORITIES else "unknown",
        responsibilities=_strs(data.get("responsibilities")),
        keywords=_strs(data.get("keywords")),
        requirements=tuple(kept),
        deal_breakers=find_deal_breakers(posting_text),
        dropped=tuple(dropped),
    )


def build_user_prompt(title: str, company: str, description: str) -> str:
    return f"Job title: {title}\nCompany: {company}\n\nPOSTING:\n{description}"


def analyze(title: str, company: str, description: str, llm: LLM, num_ctx: int) -> Analysis:
    shown = fit_description(description, description_budget(num_ctx))
    data = llm.chat_json(
        SYSTEM, build_user_prompt(title, company, shown), SCHEMA, label="analyze"
    )
    # Quotes are checked against the text the model saw; deal-breakers against the full posting.
    result = parse_analysis(data, shown)
    return Analysis(
        seniority=result.seniority,
        responsibilities=result.responsibilities,
        keywords=result.keywords,
        requirements=result.requirements,
        deal_breakers=find_deal_breakers(description),
        dropped=result.dropped,
    )
