"""`init` checklist: each check is a pure-ish function returning a `Check`."""

from __future__ import annotations

import shutil
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import Config
from .resume_io import ResumeError, load_resume


@dataclass(frozen=True)
class Check:
    name: str
    ok: bool
    detail: str
    fix: str = ""  # concrete next command when not ok
    required: bool = True


def check_resume(path: Path) -> Check:
    if not path.exists():
        return Check(
            "master resume", False, f"{path} not found",
            "resume-tailor import your-resume.md   (drafts YAML for you to correct), "
            "or copy tests/fixtures/sample_resume.yaml and edit it",
        )  # fmt: skip
    try:
        r = load_resume(path)
    except ResumeError as e:
        return Check("master resume", False, str(e), f"fix {path}")
    n = len(r.all_bullets())
    return Check("master resume", True, f"{path} ({len(r.experience)} roles, {n} bullets)")


def installed_models(cfg: Config, client: httpx.Client) -> list[str] | str:
    """Names of pulled models, or an error string if Ollama is unreachable."""
    try:
        r = client.get(f"{cfg.llm.base_url}/api/tags", timeout=5)
        r.raise_for_status()
        models = r.json().get("models", [])
        return [str(m.get("name", "")) for m in models if isinstance(m, dict)]
    except (httpx.HTTPError, ValueError) as e:
        return f"{type(e).__name__}: {e}"


def check_ollama(cfg: Config, client: httpx.Client) -> list[Check]:
    models = installed_models(cfg, client)
    if isinstance(models, str):
        return [
            Check("ollama reachable", False, f"{cfg.llm.base_url}: {models}", "ollama serve"),
        ]
    out = [Check("ollama reachable", True, cfg.llm.base_url)]
    wanted = cfg.llm.model
    have = wanted in models or f"{wanted}:latest" in models
    out.append(
        Check(
            f"model {wanted}",
            have,
            f"profile '{cfg.llm.profile}'" + ("" if have else " - not pulled"),
            "" if have else f"ollama pull {wanted}",
        )
    )
    return out


def check_jobpoller(cfg: Config) -> Check:
    exe = cfg.jobpoller_command[0]
    found = shutil.which(exe) is not None
    return Check(
        "jobpoller command",
        found,
        exe if found else f"{exe!r} not on PATH (only needed for --job-id)",
        "" if found else "set jobpoller.command in config.yaml, or use --url / --file",
        required=False,
    )


def run_checks(cfg: Config, client: httpx.Client) -> list[Check]:
    return [check_resume(cfg.resume), *check_ollama(cfg, client), check_jobpoller(cfg)]


def render(checks: list[Check]) -> str:
    lines = []
    for c in checks:
        mark = "ok  " if c.ok else ("FAIL" if c.required else "warn")
        lines.append(f"[{mark}] {c.name}: {c.detail}")
        if not c.ok and c.fix:
            lines.append(f"       -> {c.fix}")
    return "\n".join(lines)

