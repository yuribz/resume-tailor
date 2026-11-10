"""Thin CLI: argument parsing and wiring only."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import httpx

from . import doctor
from .analyze import analyze
from .cache import JsonCache
from .config import PROFILES, Config, ConfigError, load_config
from .letter import write_letter
from .llm import LLMError, OllamaLLM, stderr_progress
from .match import match_all, render_text, suggest_for_gaps
from .models import Posting
from .resume_io import ResumeError, load_resume
from .sources import SourceError, posting_from_file, posting_from_jobpoller, posting_from_url
from .tailor import plain_text, tailor
from .verify import build_context

EXAMPLE = Path(__file__).resolve().parent.parent / "config.example.yaml"


def _cmd_init(config_path: Path, profile: str | None, client: httpx.Client) -> int:
    if not config_path.exists():
        if not EXAMPLE.exists():
            print(f"error: {config_path} missing and {EXAMPLE} not found", file=sys.stderr)
            return 1
        text = EXAMPLE.read_text(encoding="utf-8")
        if profile:
            text = text.replace("profile: heavy", f"profile: {profile}", 1)
        config_path.write_text(text, encoding="utf-8")
        print(f"created {config_path} from config.example.yaml (profile: {profile or 'heavy'})")
    try:
        cfg = load_config(config_path)
    except ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    checks = doctor.run_checks(cfg, client)
    print(doctor.render(checks))
    failed = [c for c in checks if c.required and not c.ok]
    if failed:
        print(f"\n{len(failed)} required check(s) failed; fix them and rerun `resume-tailor init`.")
        return 1
    print("\nReady. Next: resume-tailor posting --url <apply link>   (then `tailor`, coming soon)")
    return 0


def _load_posting(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> Posting:
    if args.job_id is not None:
        return posting_from_jobpoller(
            args.job_id, cfg.jobpoller_command, cfg.jobpoller_config
        )
    if args.url:
        return posting_from_url(args.url, client)
    return posting_from_file(Path(args.file), args.company or "", args.title or "")


def _cmd_posting(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> int:
    try:
        p = _load_posting(cfg, args, client)
    except SourceError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"{p.title} @ {p.company}  [{p.source}]  {p.location}")
    if p.url:
        print(p.url)
    print(f"hash {p.content_hash()}  ({len(p.description)} chars)\n")
    print(p.description)
    return 0


def _cmd_match(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> int:
    try:
        resume = load_resume(cfg.resume)
        posting = _load_posting(cfg, args, client)
        llm = OllamaLLM(cfg.llm, client, JsonCache(cfg.cache_dir / "llm"), stderr_progress)
        print(f"{posting.title} @ {posting.company}  [{posting.source}]  model {cfg.llm.model}")
        analysis = analyze(
            posting.title, posting.company, posting.description, llm, cfg.llm.num_ctx
        )
        result = match_all(analysis, resume, date.today())
        if args.suggest:
            result = suggest_for_gaps(result, resume, llm)
    except (ResumeError, SourceError, LLMError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    print(f"seniority: {analysis.seniority}")
    for d in analysis.deal_breakers:
        print(f"DEAL-BREAKER? {d}")
    for t in analysis.dropped:
        print(f"dropped (quote not in posting): {t}")
    print()
    print(render_text(result, resume))
    total = sum(c.seconds for c in llm.stats)
    cached = sum(1 for c in llm.stats if c.cached)
    print(f"\nllm: {len(llm.stats)} call(s), {cached} cached, {total:.1f}s")
    return 0


def _cmd_tailor(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> int:
    rephrase = args.rephrase or cfg.rephrase
    try:
        resume = load_resume(cfg.resume)
        posting = _load_posting(cfg, args, client)
        llm = OllamaLLM(cfg.llm, client, JsonCache(cfg.cache_dir / "llm"), stderr_progress)
        print(f"{posting.title} @ {posting.company}  model {cfg.llm.model}  "
              f"{'rephrase' if rephrase else 'select-only'}")  # fmt: skip
        analysis = analyze(
            posting.title, posting.company, posting.description, llm, cfg.llm.num_ctx
        )
        result = match_all(analysis, resume, date.today())
        accepted = frozenset(x for x in (args.accept or "").split(",") if x)
        tailored = tailor(resume, analysis, result, llm if rephrase else None, accepted)
        letter = None
        if not args.no_letter:
            ctx = build_context(resume, [t for r in analysis.requirements for t in r.terms])
            letter = write_letter(posting, analysis, tailored, ctx, llm)
    except (ResumeError, SourceError, LLMError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    for d in analysis.deal_breakers:
        print(f"DEAL-BREAKER? {d}")
    print("\n" + plain_text(tailored))
    for b in tailored.flagged():
        print(f"\nFLAGGED {b.bullet_id} [{b.status}]: {b.proposal}")
        for f in b.findings:
            print(f"    {f.severity}: {f.kind} '{f.claim}' - {f.detail}")
    gaps = [m.requirement.text for m in result.by_status("gap")]
    if gaps:
        print("\nGAPS (not in your resume): " + "; ".join(gaps))
    if letter:
        print("\n--- COVER LETTER ---\n" + letter.text)
        print(f"\n({letter.words} words, {letter.attempts} attempt(s))")
        for sentence, findings in letter.removed:
            print(f"REMOVED: {sentence}")
            for f in findings:
                print(f"    {f.kind} '{f.claim}' - {f.detail}")
        for c in letter.cliches:
            print(f"STYLE: cliche remains: {c}")
    total = sum(c.seconds for c in llm.stats)
    cached = sum(1 for c in llm.stats if c.cached)
    print(f"\nllm: {len(llm.stats)} call(s), {cached} cached, {total:.1f}s")
    return 0


def _add_source_args(p: argparse.ArgumentParser) -> None:
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--job-id", type=int, help="jobpoller id (uses `jobpoller show --json`)")
    src.add_argument("--url", help="Greenhouse/Lever/Ashby posting or apply link")
    src.add_argument("--file", help="posting saved as a text file")
    p.add_argument("--company", help="with --file")
    p.add_argument("--title", help="with --file")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="resume-tailor", description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-c", "--config", default="config.yaml", type=Path)
    sub = ap.add_subparsers(dest="cmd", required=True)

    init = sub.add_parser("init", parents=[common], help="setup checklist")
    init.add_argument("--profile", choices=sorted(PROFILES), help="profile for a new config")

    post = sub.add_parser(
        "posting", parents=[common], help="fetch and print a normalized posting (no LLM)"
    )
    _add_source_args(post)

    mt = sub.add_parser("match", parents=[common], help="analyze a posting and match your resume")
    _add_source_args(mt)
    mt.add_argument("--suggest", action="store_true", help="ask the LLM about gaps (advisory)")

    tl = sub.add_parser("tailor", parents=[common], help="tailored resume + cover letter preview")
    _add_source_args(tl)
    tl.add_argument("--rephrase", action="store_true", help="allow verified rewording")
    tl.add_argument("--accept", help="comma-separated bullet ids whose blocked rewrite you accept")
    tl.add_argument("--no-letter", action="store_true", help="skip the cover letter")
    return ap


def main(argv: Sequence[str] | None = None, client: httpx.Client | None = None) -> int:
    args = build_parser().parse_args(argv)
    own = client is None
    http = client or httpx.Client()
    try:
        if args.cmd == "init":
            return _cmd_init(args.config, args.profile, http)
        try:
            cfg = load_config(args.config)
        except ConfigError as e:
            print(f"error: {e}", file=sys.stderr)
            return 1
        if args.cmd == "posting":
            return _cmd_posting(cfg, args, http)
        if args.cmd == "match":
            return _cmd_match(cfg, args, http)
        if args.cmd == "tailor":
            return _cmd_tailor(cfg, args, http)
        return 2
    finally:
        if own:
            http.close()



