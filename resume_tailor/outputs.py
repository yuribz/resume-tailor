"""Writing a run to disk, the state file behind `review`, and the idempotency check."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .htmlrender import render_fitted
from .models import Posting
from .pipeline import Options, Result
from .render import (
    letter_markdown,
    letter_pdf,
    match_markdown,
    resume_markdown,
    resume_pdf_fitted,
)
from .resume_io import Resume

STATE = "state.json"
STATE_VERSION = 1


def slug(text: str, limit: int = 32) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].strip("-") or "x"


def output_dir(root: Path, p: Posting) -> Path:
    ident = slug(p.ref, 24) if p.ref else p.content_hash()[:8]
    return root / f"{slug(p.company)}-{slug(p.title, 40)}-{ident}"


def build_state(r: Result, key: str, model: str, opts: Options, files: list[str]) -> dict[str, Any]:
    """Everything `review` needs, as plain JSON. No timestamps: same inputs, same bytes."""
    reqs = []
    for m in r.match.matches:
        reqs.append({
            "id": m.requirement.id, "text": m.requirement.text, "level": m.requirement.level,
            "status": m.status, "terms": list(m.requirement.terms), "notes": list(m.notes),
            "evidence": [{"bullet_id": e.bullet_id, "via": e.via, "matched": e.matched}
                         for e in m.evidence],
            "suggestions": [asdict(s) for s in m.suggestions],
        })  # fmt: skip
    letter = None
    if r.letter:
        letter = {
            "words": r.letter.words,
            "removed": [{"sentence": s, "findings": [asdict(f) for f in fs]}
                        for s, fs in r.letter.removed],
            "cliches": list(r.letter.cliches),
            "bends": [{"skill": k, "sentence": s} for k, s in r.letter.bends],
            "stretches": [{"words": k, "sentence": s} for k, s in r.letter.stretches],
            "style": list(r.letter.style),
        }  # fmt: skip
    p = r.posting
    return {
        "version": STATE_VERSION, "key": key, "model": model, "rephrase": opts.rephrase,
        "accepted": sorted(opts.accepted), "files": files,
        "posting": {"company": p.company, "title": p.title, "url": p.url, "source": p.source,
                    "ref": p.ref, "hash": p.content_hash()},
        "deal_breakers": list(r.analysis.deal_breakers),
        "dropped": list(r.analysis.dropped),
        "requirements": reqs,
        "flagged": [
            {"bullet_id": b.bullet_id, "status": b.status, "original": b.original,
             "proposal": b.proposal, "findings": [asdict(f) for f in b.findings]}
            for b in r.tailored.flagged()
        ],
        "letter": letter,
    }  # fmt: skip


def write_outputs(
    root: Path,
    r: Result,
    resume: Resume,
    key: str,
    model: str,
    opts: Options,
    template: Path | None = None,
) -> tuple[Path, list[str]]:
    out = output_dir(root, r.posting)
    out.mkdir(parents=True, exist_ok=True)
    html_text = ""
    if template:
        html_text, resume_bytes, pages = render_fitted(r.tailored, template)
    else:
        resume_bytes, pages = resume_pdf_fitted(r.tailored)
    if pages > 1:
        print(
            f"warning: resume.pdf is {pages} pages even at the tightest layout; "
            "trim roles or bullets in your master resume (nothing was cut automatically)",
            file=sys.stderr,
        )
    files: dict[str, str | bytes] = {
        "resume.md": resume_markdown(r.tailored),
        "resume.pdf": resume_bytes,
        "match.md": match_markdown(r, resume),
    }
    if html_text:
        files["resume.html"] = html_text
    if r.letter:
        files["cover_letter.md"] = letter_markdown(r.letter)
        files["cover_letter.pdf"] = letter_pdf(r.letter)
    for name, content in files.items():
        path = out / name
        if isinstance(content, bytes):
            path.write_bytes(content)
        else:
            path.write_text(content, encoding="utf-8")
    names = sorted(files)
    state = build_state(r, key, model, opts, names)
    text = json.dumps(state, indent=2, ensure_ascii=False) + "\n"
    (out / STATE).write_text(text, encoding="utf-8")
    return out, names


def up_to_date(out: Path, key: str) -> dict[str, Any] | None:
    """The saved state if this directory already holds the result for `key` (all files present)."""
    try:
        state = json.loads((out / STATE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(state, dict) or state.get("key") != key:
        return None
    if not all((out / f).exists() for f in state.get("files", [])):
        return None
    return state
