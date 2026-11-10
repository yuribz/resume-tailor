"""Thin CLI: argument parsing and wiring only."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import httpx

from . import doctor
from .config import PROFILES, Config, ConfigError, load_config
from .models import Posting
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
    src = post.add_mutually_exclusive_group(required=True)
    src.add_argument("--job-id", type=int, help="jobpoller id (uses `jobpoller show --json`)")
    src.add_argument("--url", help="Greenhouse/Lever/Ashby posting or apply link")
    src.add_argument("--file", help="posting saved as a text file")
    post.add_argument("--company", help="with --file")
    post.add_argument("--title", help="with --file")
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
        return 2
    finally:
        if own:
            http.close()



