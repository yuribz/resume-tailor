"""Thin CLI: argument parsing and wiring only."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

import httpx

from . import doctor
from .analyze import analyze, description_budget
from .cache import JsonCache
from .compare import check_models_pulled, compare_models, render_comparison
from .config import PROFILES, Config, ConfigError, load_config
from .htmlrender import TemplateError, find_template, fingerprint
from .importer import ImportDraftError, import_resume
from .llm import LLMError, OllamaLLM, stderr_progress
from .match import match_all, render_text, suggest_for_gaps
from .models import Posting
from .outputs import STATE, output_dir, up_to_date, write_outputs
from .pipeline import Options, run_key, run_pipeline
from .report import review_text
from .resume_io import ResumeError, load_resume
from .sources import SourceError, posting_from_file, posting_from_jobpoller, posting_from_url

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
    print("\nReady. Next: resume-tailor tailor --url <apply link>")
    print("(or --job-id N from jobpoller, or --file posting.txt)")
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
    today = date.today()
    try:
        name = args.template if args.template is not None else cfg.template
        tpl = find_template(name, cfg.template_dir) if name else None
        opts = Options(
            rephrase=args.rephrase or cfg.rephrase,
            accepted=frozenset(x for x in (args.accept or "").split(",") if x),
            letter=not args.no_letter,
            suggest=args.suggest,
            template_id=fingerprint(tpl) if tpl else "",
        )
        resume = load_resume(cfg.resume)
        posting = _load_posting(cfg, args, client)
        key = run_key(cfg.resume, posting, cfg.llm, opts, today)
        out = output_dir(cfg.output_dir, posting)
        saved = None if args.force else up_to_date(out, key)
        if saved:
            print(f"up to date, reused: {out}  (use --force to regenerate)")
            print("\n" + review_text(saved, str(out)))
            return 0
        llm = OllamaLLM(cfg.llm, client, JsonCache(cfg.cache_dir / "llm"), stderr_progress)
        mode = "rephrase" if opts.rephrase else "select-only"
        print(f"{posting.title} @ {posting.company}  model {cfg.llm.model}  {mode}")
        result = run_pipeline(posting, resume, llm, cfg.llm.num_ctx, opts, today)
        out, _ = write_outputs(
            cfg.output_dir, result, resume, key, cfg.llm.model, opts, tpl
        )
    except (ResumeError, SourceError, LLMError, TemplateError, OSError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    state = json.loads((out / STATE).read_text(encoding="utf-8"))
    print("\n" + review_text(state, str(out)))
    total = sum(c.seconds for c in llm.stats)
    cached = sum(1 for c in llm.stats if c.cached)
    print(f"\nllm: {len(llm.stats)} call(s), {cached} cached, {total:.1f}s")
    return 0


def _cmd_compare(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> int:
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if len(models) < 2:
        print("error: --models needs two or more, e.g. qwen3:4b,qwen3:14b", file=sys.stderr)
        return 1
    if problem := check_models_pulled(cfg, client, models):
        print(f"error: {problem}", file=sys.stderr)
        return 1
    opts = Options(rephrase=args.rephrase or cfg.rephrase, letter=True, suggest=args.suggest)
    try:
        resume = load_resume(cfg.resume)
        posting = _load_posting(cfg, args, client)
        print(f"{posting.title} @ {posting.company}: comparing {', '.join(models)}")
        runs = compare_models(
            cfg, posting, resume, models, client, opts, date.today(), args.cached, stderr_progress
        )
    except (ResumeError, SourceError, LLMError) as e:
        print(f"\nerror: {e}", file=sys.stderr)
        return 1
    print("\n" + render_comparison(runs))
    return 0


def _cmd_import(cfg: Config, args: argparse.Namespace, client: httpx.Client) -> int:
    out = Path(args.out) if args.out else cfg.resume.with_name("master.draft.yaml")
    if out.exists() and not args.force:
        print(f"error: {out} exists; pass --force to overwrite it", file=sys.stderr)
        return 1
    if out.resolve() == cfg.resume.resolve():
        print("error: will not overwrite your master resume", file=sys.stderr)
        return 1
    try:
        text = Path(args.file).read_text(encoding="utf-8")
        llm = OllamaLLM(cfg.llm, client, JsonCache(cfg.cache_dir / "llm"), stderr_progress)
        budget = description_budget(cfg.llm.num_ctx) // 2  # the JSON answer needs room too
        yaml_text, checks, problem = import_resume(text, llm, budget)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(yaml_text, encoding="utf-8")
    except (OSError, ImportDraftError, LLMError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"wrote DRAFT {out}")
    print(f"  {len(checks)} item(s) marked CHECK (not found verbatim in your text)")
    if problem:
        print(f"  does not load yet: {problem}")
    print("Review every line, fix it, then save it as your master resume:")
    print(f"  mv {out} {cfg.resume}")
    return 0


def _cmd_review(args: argparse.Namespace) -> int:
    path = Path(args.dir) / STATE
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        print(f"error: cannot read {path}: {e}", file=sys.stderr)
        print("is this a directory made by `resume-tailor tailor`?", file=sys.stderr)
        return 1
    print(review_text(state, str(args.dir)))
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
    tl.add_argument("--suggest", action="store_true", help="ask the model about gaps (advisory)")
    tl.add_argument("--force", action="store_true", help="regenerate even if up to date")
    tl.add_argument(
        "--template", default=None,
        help="HTML/CSS template: built-in name, folder under resume/templates, or a path "
        "(\"\" = plain layout)",
    )

    cp = sub.add_parser("compare", parents=[common], help="same job through several models")
    _add_source_args(cp)
    cp.add_argument("--models", required=True, help="comma-separated, e.g. qwen3:4b,qwen3:14b")
    cp.add_argument("--rephrase", action="store_true")
    cp.add_argument("--suggest", action="store_true")
    cp.add_argument("--cached", action="store_true", help="reuse cached model calls (skews timing)")

    im = sub.add_parser("import", parents=[common], help="draft a master resume from text")
    im.add_argument("file", help="your resume as .md or .txt")
    im.add_argument("--out", help="where to write the draft (default: next to the master)")
    im.add_argument("--force", action="store_true", help="overwrite an existing draft")

    rv = sub.add_parser("review", help="show flagged lines, gaps and deal-breakers")
    rv.add_argument("dir", type=Path, help="an output directory made by `tailor`")
    return ap


def main(argv: Sequence[str] | None = None, client: httpx.Client | None = None) -> int:
    args = build_parser().parse_args(argv)
    own = client is None
    http = client or httpx.Client()
    try:
        if args.cmd == "init":
            return _cmd_init(args.config, args.profile, http)
        if args.cmd == "review":
            return _cmd_review(args)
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
        if args.cmd == "compare":
            return _cmd_compare(cfg, args, http)
        if args.cmd == "import":
            return _cmd_import(cfg, args, http)
        return 2
    finally:
        if own:
            http.close()



