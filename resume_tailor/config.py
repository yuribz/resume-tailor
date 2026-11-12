"""Config loading. Profiles mirror jobpoller's `llm.profile`; explicit keys override presets."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    pass


PROFILES: dict[str, dict[str, Any]] = {
    "light": {"model": "qwen3:4b", "num_ctx": 4096, "timeout_seconds": 600},
    "balanced": {"model": "qwen3:8b", "num_ctx": 6144, "timeout_seconds": 400},
    "heavy": {"model": "qwen3:14b", "num_ctx": 8192, "timeout_seconds": 180},
}
DEFAULT_PROFILE = "heavy"


@dataclass(frozen=True)
class LLMConfig:
    profile: str = DEFAULT_PROFILE
    base_url: str = "http://localhost:11434"
    model: str = "qwen3:14b"
    num_ctx: int = 8192
    timeout_seconds: float = 180.0
    temperature: float = 0.1
    keep_alive: str = "10m"


@dataclass(frozen=True)
class Config:
    path: Path
    llm: LLMConfig
    resume: Path
    output_dir: Path
    cache_dir: Path
    rephrase: bool = False
    template: str = ""  # HTML template name or folder; empty = built-in fpdf2 layout
    template_dir: Path = Path("resume/templates")
    jobpoller_command: tuple[str, ...] = field(default=("jobpoller",))
    jobpoller_config: Path | None = None


def _resolve(base: Path, value: object) -> Path:
    p = Path(str(value)).expanduser()
    return p if p.is_absolute() else (base / p).resolve()


def parse_config(raw: object, path: Path) -> Config:
    if raw is None:
        raw = {}
    if not isinstance(raw, dict):
        raise ConfigError(f"{path}: expected a mapping at the top level")
    base = path.parent

    llm_raw = raw.get("llm") or {}
    if not isinstance(llm_raw, dict):
        raise ConfigError("llm: expected a mapping")
    profile = str(llm_raw.get("profile", DEFAULT_PROFILE))
    if profile not in PROFILES:
        raise ConfigError(f"llm.profile must be one of {sorted(PROFILES)}, got {profile!r}")
    preset = PROFILES[profile]
    try:
        llm = LLMConfig(
            profile=profile,
            base_url=str(llm_raw.get("base_url", "http://localhost:11434")).rstrip("/"),
            model=str(llm_raw.get("model", preset["model"])),
            num_ctx=int(llm_raw.get("num_ctx", preset["num_ctx"])),
            timeout_seconds=float(llm_raw.get("timeout_seconds", preset["timeout_seconds"])),
            temperature=float(llm_raw.get("temperature", 0.1)),
            keep_alive=str(llm_raw.get("keep_alive", "10m")),
        )
    except (TypeError, ValueError) as e:
        raise ConfigError(f"llm: bad value ({e})") from e
    if not 0 <= llm.temperature <= 1:
        raise ConfigError("llm.temperature must be between 0 and 1")
    if llm.num_ctx < 1024:
        raise ConfigError("llm.num_ctx must be at least 1024")

    tailor = raw.get("tailor") or {}
    jp = raw.get("jobpoller") or {}
    if not isinstance(tailor, dict) or not isinstance(jp, dict):
        raise ConfigError("tailor/jobpoller: expected a mapping")
    command = jp.get("command", ["jobpoller"])
    if not isinstance(command, list) or not command or not all(isinstance(c, str) for c in command):
        raise ConfigError("jobpoller.command must be a non-empty list of strings")

    return Config(
        path=path,
        llm=llm,
        resume=_resolve(base, raw.get("resume", "resume/master.yaml")),
        output_dir=_resolve(base, raw.get("output_dir", "output")),
        cache_dir=_resolve(base, raw.get("cache_dir", ".cache")),
        rephrase=bool(tailor.get("rephrase", False)),
        template=str(tailor.get("template") or ""),
        template_dir=_resolve(base, tailor.get("template_dir", "resume/templates")),
        jobpoller_command=tuple(command),
        jobpoller_config=_resolve(base, jp["config"]) if jp.get("config") else None,
    )


def load_config(path: Path) -> Config:
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as e:
        raise ConfigError(f"cannot read {path}: {e} (run `resume-tailor init`)") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"{path}: invalid YAML: {e}") from e
    return parse_config(raw, path)
