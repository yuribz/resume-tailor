"""`import`: turn a plain-text/markdown resume into a YAML DRAFT for you to correct.

The model's output is a draft, never truth. Code checks what it can: contact details come from
regexes over your text, every bullet must appear verbatim in the source (otherwise it is marked
CHECK), ids are generated, tags come from your own skills list. You review the file by hand.
"""

from __future__ import annotations

import json
import re
from typing import Any

import yaml

from .llm import LLM
from .resume_io import ResumeError, parse_resume
from .terms import BUILTIN_SAME, contains

HEADER = """# DRAFT written by `resume-tailor import`. A language model wrote it: it is NOT truth.
# Review EVERY line against your real resume before saving it as your master file.
#  - Lines marked "CHECK" were not found verbatim in your text: fix or delete them.
#  - Dates must be YYYY or YYYY-MM (end may be "present").
#  - Tags are guesses from your skills list; add the terms that describe each bullet.
"""

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "name": {"type": "string"}, "location": {"type": "string"}, "email": {"type": "string"},
        "phone": {"type": "string"}, "links": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
        "skills": {"type": "array", "items": {"type": "object", "properties": {
            "group": {"type": "string"}, "items": {"type": "array", "items": {"type": "string"}}},
            "required": ["group", "items"]}},
        "experience": {"type": "array", "items": {"type": "object", "properties": {
            "role": {"type": "string"}, "company": {"type": "string"},
            "location": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
            "bullets": {"type": "array", "items": {"type": "string"}}},
            "required": ["role", "company", "start", "end", "bullets"]}},
        "education": {"type": "array", "items": {"type": "object", "properties": {
            "school": {"type": "string"}, "degree": {"type": "string"},
            "start": {"type": "string"}, "end": {"type": "string"}},
            "required": ["school", "degree"]}},
        "projects": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "link": {"type": "string"},
            "bullets": {"type": "array", "items": {"type": "string"}}},
            "required": ["name", "bullets"]}},
        "certifications": {"type": "array", "items": {"type": "object", "properties": {
            "name": {"type": "string"}, "issuer": {"type": "string"}, "date": {"type": "string"}},
            "required": ["name"]}},
    },
    "required": ["name", "skills", "experience", "education", "projects", "certifications"],
}  # fmt: skip

SYSTEM = """You convert a resume's text into structured data. Rules:
- Copy text EXACTLY as written. Do not rephrase, summarise, merge, fix or improve anything.
- Each bullet is one bullet from the resume, word for word, without its bullet marker.
- Never invent a company, title, date, degree, skill or number. Use "" when something is absent.
- Dates: "YYYY-MM" or "YYYY"; for a current job the end is "present".
- skills: keep the resume's own groups; if it has one flat list use the group "Skills".
- Respond with JSON only."""


class ImportDraftError(ValueError):
    """The text cannot be imported (too long for the model's window, or empty)."""


def _canon(s: str) -> str:
    s = s.translate({0x2019: "'", 0x2018: "'", 0x201C: '"', 0x201D: '"', 0x2013: "-", 0x2014: "-"})
    s = re.sub(r"^\s*[-*•]\s*", "", s)
    return re.sub(r"\s+", " ", s).strip().casefold()


def in_source(value: str, source: str) -> bool:
    return bool(value.strip()) and _canon(value) in _canon(source)


_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<![\w])\+?\(?\d[\d\s().-]{7,}\d(?![\w])")
_LINK = re.compile(
    r"(?:https?://)?(?:www\.)?(?:linkedin\.com|github\.com|gitlab\.com)/[\w./%-]+", re.I
)


def contact_from_text(text: str) -> dict[str, Any]:
    """Contact details found by regex: these override whatever the model wrote."""
    email = _EMAIL.search(text)
    phone = next((m.group().strip() for m in _PHONE.finditer(text)
                  if len(re.sub(r"\D", "", m.group())) >= 9), "")  # fmt: skip
    links = list(dict.fromkeys(m.group().rstrip(".,)") for m in _LINK.finditer(text)))
    return {"email": email.group() if email else "", "phone": phone, "links": links}


def slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:28].strip("-") or "item"


def _unique(base: str, used: set[str]) -> str:
    cand, n = base, 2
    while cand in used:
        cand, n = f"{base}-{n}", n + 1
    used.add(cand)
    return cand


_MONTHS = {m: i for i, m in enumerate(
    "jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}  # fmt: skip
_CURRENT = {"present", "current", "now", "ongoing", "today", "to date"}


def normalize_date(value: str) -> str:
    """'Jun 2021' / 'June 2021' / '06/2021' / '2021' -> YYYY-MM or YYYY; 'Present' -> present.

    Done in code, not by the model: models copy dates verbatim when they feel like it.
    Anything unrecognised is returned unchanged so validation points at it."""
    v = value.strip().strip(".")
    if v.casefold() in _CURRENT:
        return "present"
    if re.fullmatch(r"\d{4}(-\d{2})?", v):
        return v
    m = re.fullmatch(r"([A-Za-z]{3,9})\.?,?\s+(\d{4})", v)
    if m and m.group(1)[:3].casefold() in _MONTHS:
        return f"{m.group(2)}-{_MONTHS[m.group(1)[:3].casefold()]:02d}"
    m = re.fullmatch(r"(\d{1,2})[/.-](\d{4})", v)
    if m and 1 <= int(m.group(1)) <= 12:
        return f"{m.group(2)}-{int(m.group(1)):02d}"
    return value.strip()


def _q(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _vocab(draft: dict[str, Any]) -> list[str]:
    items = [i for g in draft.get("skills", []) for i in g.get("items", []) if isinstance(i, str)]
    return list(dict.fromkeys([*items, *(g[0] for g in BUILTIN_SAME)]))


def _tags(text: str, vocab: list[str]) -> list[str]:
    return list(dict.fromkeys(t.lower() for t in vocab if contains(text, t)))


_REQUIRED = {"skills": ("items",), "experience": ("company", "role"), "education": ("school",),
             "projects": ("name",), "certifications": ("name",)}  # fmt: skip


def drop_empty(draft: dict[str, Any]) -> dict[str, Any]:
    """Models pad lists with blank placeholder entries; an entry with no identifying text goes."""
    out = dict(draft)
    for section, keys in _REQUIRED.items():
        rows = draft.get(section)
        if isinstance(rows, list):
            out[section] = [r for r in rows if isinstance(r, dict) and any(r.get(k) for k in keys)]
    return out


_SECTION_WORDS = {
    "education": r"education|academic",
    "projects": r"projects?",
    "certifications": r"certifications?|licenses?",
    "experience": r"experience|employment|work history",
    "skills": r"skills|technologies|technical",
}


def missing_sections(draft: dict[str, Any], source: str) -> list[str]:
    """Sections the source has a heading for but the draft has no entries for.

    A model that drops a whole section leaves nothing to mark CHECK, so look for it by heading."""
    out = []
    for key, words in _SECTION_WORDS.items():
        heading = re.compile(rf"^\s*(#+\s*|\*\*)\s*({words})\b", re.I | re.M)
        if heading.search(source) and not draft.get(key):
            out.append(key)
    return out


def build_yaml(draft: dict[str, Any], source: str) -> tuple[str, list[str]]:
    """Render the draft as commented YAML. Returns (text, list of things marked CHECK)."""
    draft = drop_empty(draft)
    checks: list[str] = []
    gone = missing_sections(draft, source)
    checks += [f"section missing from the draft: {k}" for k in gone]
    used: set[str] = set()
    vocab = _vocab(draft)
    over = contact_from_text(source)

    def field(key: str, value: str, indent: str) -> str:
        mark = ""
        if value and not in_source(value, source):
            mark = "  # CHECK: not found verbatim in your text"
            checks.append(f"{key}: {value}")
        return f"{indent}{key}: {_q(value)}{mark}"

    name = str(draft.get("name", "")).strip()
    lines = [HEADER.rstrip()]
    for k in gone:
        lines.append(f"# WARNING: your text has a {k.upper()} section but nothing was extracted")
    lines += ["", "contact:", field("name", name, "  ")]
    lines.append(field("location", str(draft.get("location", "")).strip(), "  "))
    lines.append(f"  email: {_q(over['email'] or str(draft.get('email', '')).strip())}")
    lines.append(f"  phone: {_q(over['phone'] or str(draft.get('phone', '')).strip())}")
    links = over["links"] or [str(x) for x in draft.get("links", [])]
    lines.append("  links: [" + ", ".join(_q(x) for x in links) + "]")
    lines.append(field("summary", str(draft.get("summary", "")).strip(), ""))

    lines += ["", "skills:"]
    for g in draft.get("skills", []):
        lines.append(f"  - group: {_q(str(g.get('group', 'Skills')))}")
        items = [str(i) for i in g.get("items", [])]
        flat = ", ".join(_q(i) for i in items)
        mark = ""
        missing = [i for i in items if not in_source(i, source)]
        if missing:
            mark = "  # CHECK: not in your text: " + ", ".join(missing)
            checks += [f"skill: {m}" for m in missing]
        lines.append(f"    items: [{flat}]{mark}")

    def bullets(rows: list[Any], prefix: str, indent: str) -> list[str]:
        out = [f"{indent}bullets:"] if rows else []
        for n, b in enumerate(rows, 1):
            text = str(b).strip()
            mark = ""
            if not in_source(text, source):
                mark = "  # CHECK: not found verbatim in your text"
                checks.append(f"bullet: {text}")
            tags = ", ".join(_q(t) for t in _tags(text, vocab))
            out.append(f"{indent}  - id: {_unique(f'{prefix}-{n}', used)}")
            out.append(f"{indent}    text: {_q(text)}{mark}")
            out.append(f"{indent}    tags: [{tags}]")
        return out

    lines += ["", "experience:"]
    for e in draft.get("experience", []):
        eid = _unique(slug(str(e.get("company", ""))), used)
        lines.append(f"  - id: {eid}")
        lines.append(field("role", str(e.get("role", "")).strip(), "    "))
        lines.append(field("company", str(e.get("company", "")).strip(), "    "))
        lines.append(f"    location: {_q(str(e.get('location', '')).strip())}")
        lines.append(f"    start: {_q(normalize_date(str(e.get('start', ''))))}")
        lines.append(f"    end: {_q(normalize_date(str(e.get('end', ''))))}")
        lines += bullets(e.get("bullets", []), eid, "    ")

    if draft.get("education"):
        lines += ["", "education:"]
    for ed in draft.get("education", []):
        lines.append(f"  - id: {_unique(slug(str(ed.get('school', ''))), used)}")
        lines.append(field("school", str(ed.get("school", "")).strip(), "    "))
        lines.append(field("degree", str(ed.get("degree", "")).strip(), "    "))
        lines.append(f"    start: {_q(normalize_date(str(ed.get('start', ''))))}")
        lines.append(f"    end: {_q(normalize_date(str(ed.get('end', ''))))}")
    if draft.get("projects"):
        lines += ["", "projects:"]
    for p in draft.get("projects", []):
        pid = _unique(slug(str(p.get("name", ""))), used)
        lines.append(f"  - id: {pid}")
        lines.append(field("name", str(p.get("name", "")).strip(), "    "))
        lines.append(f"    link: {_q(str(p.get('link', '')).strip())}")
        lines += bullets(p.get("bullets", []), pid, "    ")
    if draft.get("certifications"):
        lines += ["", "certifications:"]
    for c in draft.get("certifications", []):
        lines.append(f"  - id: {_unique(slug(str(c.get('name', ''))), used)}")
        lines.append(field("name", str(c.get("name", "")).strip(), "    "))
        lines.append(f"    issuer: {_q(str(c.get('issuer', '')).strip())}")
        lines.append(f"    date: {_q(normalize_date(str(c.get('date', ''))))}")
    return "\n".join(lines) + "\n", checks


def validation_problem(yaml_text: str) -> str:
    """Empty string if the draft already loads as a master resume, else what to fix."""
    try:
        parse_resume(yaml.safe_load(yaml_text))
    except (ResumeError, yaml.YAMLError) as e:
        return str(e)
    return ""


def import_resume(text: str, llm: LLM, max_chars: int) -> tuple[str, list[str], str]:
    """(yaml draft, CHECK items, validation problem or '')."""
    if not text.strip():
        raise ImportDraftError("the resume text is empty")
    if len(text) > max_chars:
        raise ImportDraftError(
            f"the resume is {len(text)} characters but this profile's window fits about "
            f"{max_chars}. Use a heavier llm.profile (or raise llm.num_ctx), or trim the text."
        )
    draft = llm.chat_json(SYSTEM, f"RESUME TEXT:\n{text}", SCHEMA, label="import")
    out, checks = build_yaml(draft, text)
    return out, checks, validation_problem(out)
