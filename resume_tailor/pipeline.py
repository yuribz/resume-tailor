"""The whole job as one function: analyze -> match -> tailor -> (letter). Shared by the commands."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from . import analyze as analyze_mod
from . import letter as letter_mod
from . import match as match_mod
from . import tailor as tailor_mod
from .analyze import analyze
from .cache import key_of
from .config import LLMConfig
from .letter import LetterResult, write_letter
from .llm import LLM
from .match import match_all, suggest_for_gaps
from .models import Analysis, MatchResult, Posting
from .resume_io import Resume
from .tailor import TailoredResume, tailor
from .verify import build_context


@dataclass(frozen=True)
class Options:
    rephrase: bool = False
    accepted: frozenset[str] = frozenset()
    letter: bool = True
    suggest: bool = False
    template_id: str = ""  # fingerprint of the HTML template, so editing it regenerates


@dataclass(frozen=True)
class Result:
    posting: Posting
    analysis: Analysis
    match: MatchResult
    tailored: TailoredResume
    letter: LetterResult | None


def prompts_fingerprint() -> str:
    """Changes whenever any prompt changes, so cached results never outlive their prompts."""
    return key_of(
        analyze_mod.SYSTEM, analyze_mod.SCHEMA, tailor_mod.REPHRASE_SYSTEM, letter_mod.SYSTEM,
        match_mod.SUGGEST_SYSTEM,
    )[:12]  # fmt: skip


_CODE = (
    "analyze", "letter", "letter_plan", "match", "outputs", "pipeline", "render", "tailor",
    "terms", "verify",
)  # fmt: skip


def code_fingerprint() -> str:
    """Hash of the modules that decide the output, so changed logic never reuses stale files."""
    here = Path(__file__).parent
    h = hashlib.sha256()
    for name in _CODE:
        h.update((here / f"{name}.py").read_bytes())
    return h.hexdigest()[:12]


def run_key(resume_path: Path, posting: Posting, llm: LLMConfig, opts: Options, today: date) -> str:
    """Identity of one run: same resume + posting + model + options + prompts -> same outputs.

    The month is included because years-of-experience estimates depend on today's date."""
    return key_of(
        resume_path.read_bytes().hex(), posting.content_hash(), llm.model, llm.num_ctx,
        llm.temperature, opts.rephrase, sorted(opts.accepted), opts.letter, opts.suggest,
        opts.template_id,
        prompts_fingerprint(), code_fingerprint(), f"{today.year}-{today.month}",
    )  # fmt: skip


def run_pipeline(
    posting: Posting, resume: Resume, llm: LLM, num_ctx: int, opts: Options, today: date
) -> Result:
    analysis = analyze(posting.title, posting.company, posting.description, llm, num_ctx)
    matched = match_all(analysis, resume, today)
    if opts.suggest:
        matched = suggest_for_gaps(matched, resume, llm)
    tailored = tailor(resume, analysis, matched, llm if opts.rephrase else None, opts.accepted)
    letter = None
    if opts.letter:
        ctx = build_context(resume, tailor_mod.posting_terms(analysis))
        letter = write_letter(posting, analysis, tailored, ctx, llm, matched)
    return Result(posting, analysis, matched, tailored, letter)
