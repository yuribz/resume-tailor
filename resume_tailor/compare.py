"""`compare`: the same job through several models, to choose a profile by measurement."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import date

import httpx

from .cache import JsonCache
from .config import Config
from .doctor import installed_models
from .llm import CallStats, OllamaLLM, Progress
from .models import Posting, RequirementMatch
from .pipeline import Options, Result, run_pipeline
from .resume_io import Resume


@dataclass(frozen=True)
class ModelRun:
    model: str
    result: Result
    stats: tuple[CallStats, ...]

    @property
    def seconds(self) -> float:
        return sum(c.seconds for c in self.stats)

    @property
    def tokens(self) -> int:
        return sum(c.tokens for c in self.stats)

    @property
    def calls(self) -> int:
        return len(self.stats)

    @property
    def cached(self) -> int:
        return sum(1 for c in self.stats if c.cached)


def check_models_pulled(cfg: Config, client: httpx.Client, models: list[str]) -> str:
    """Empty string if all are available, else a message with the exact pull commands."""
    have = installed_models(cfg, client)
    if isinstance(have, str):
        return f"cannot reach ollama at {cfg.llm.base_url}: {have}"
    missing = [m for m in models if m not in have and f"{m}:latest" not in have]
    return "not pulled: " + "; ".join(f"ollama pull {m}" for m in missing) if missing else ""


def compare_models(
    cfg: Config,
    posting: Posting,
    resume: Resume,
    models: list[str],
    client: httpx.Client,
    opts: Options,
    today: date,
    use_cache: bool,
    progress: Progress | None = None,
) -> list[ModelRun]:
    runs = []
    for model in models:
        llm_cfg = replace(cfg.llm, model=model)
        cache = JsonCache(cfg.cache_dir / "llm") if use_cache else None
        llm = OllamaLLM(llm_cfg, client, cache, progress)
        result = run_pipeline(posting, resume, llm, llm_cfg.num_ctx, opts, today)
        runs.append(ModelRun(model, result, tuple(llm.stats)))
    return runs


# --- report (pure) ---------------------------------------------------------------------------


def _norm(text: str) -> str:
    return re.sub(r"\W+", " ", text).strip().casefold()


def _key(m: RequirementMatch) -> str:
    """Align requirements across models: same posting quote AND same skill terms.

    The quote alone is not enough: one sentence ("Python and Rust") yields several requirements.
    Requirements without terms fall back to their wording."""
    r = m.requirement
    what = ",".join(sorted(_norm(t) for t in r.terms)) or _norm(r.text)
    return f"{_norm(r.quote)}|{what}"


def _selected(run: ModelRun) -> dict[str, set[str]]:
    return {r.entry.id: {b.bullet_id for b in r.bullets} for r in run.result.tailored.roles}


def render_comparison(runs: list[ModelRun]) -> str:
    names = [r.model for r in runs]
    w = max(len(n) for n in names) + 2
    out = ["COMPARISON  " + "  ".join(n.ljust(w) for n in names), ""]

    def row(label: str, vals: list[str]) -> None:
        out.append(f"{label:<28}" + "  ".join(v.ljust(w) for v in vals))

    row("requirements found", [str(len(r.result.analysis.requirements)) for r in runs])
    for status in ("covered", "partial", "gap", "review"):
        row(f"  {status}", [str(len(r.result.match.by_status(status))) for r in runs])
    row("quotes rejected", [str(len(r.result.analysis.dropped)) for r in runs])
    row("seniority read", [r.result.analysis.seniority for r in runs])
    row("deal-breakers found", [str(len(r.result.analysis.deal_breakers)) for r in runs])
    row("flagged resume lines", [str(len(r.result.tailored.flagged())) for r in runs])
    row("letter words", [str(r.result.letter.words) if r.result.letter else "-" for r in runs])
    row("letter sentences removed",
        [str(len(r.result.letter.removed)) if r.result.letter else "-" for r in runs])  # fmt: skip
    row("letter drafts", [str(r.result.letter.attempts) if r.result.letter else "-" for r in runs])
    row("model calls (cached)", [f"{r.calls} ({r.cached})" for r in runs])
    row("time, uncached calls", [f"{r.seconds:.1f}s" for r in runs])
    row("tokens/second", [f"{r.tokens / r.seconds:.0f}" if r.seconds > 0 else "-" for r in runs])

    base = runs[0]
    for other in runs[1:]:
        out += ["", f"DIFFERENCES: {base.model} vs {other.model}"]
        a = {_key(m): m for m in base.result.match.matches}
        b = {_key(m): m for m in other.result.match.matches}
        for k in a.keys() - b.keys():
            out.append(f"  only {base.model} found: {a[k].requirement.text}")
        for k in b.keys() - a.keys():
            out.append(f"  only {other.model} found: {b[k].requirement.text}")
        for k in a.keys() & b.keys():
            if a[k].status != b[k].status:
                out.append(f"  status differs for '{a[k].requirement.text}': "
                           f"{a[k].status} vs {b[k].status}")  # fmt: skip
        sa, sb = _selected(base), _selected(other)
        for eid in sa:
            if sa[eid] != sb.get(eid, set()):
                got = sorted(sb.get(eid, set()))
                out.append(f"  bullets for {eid}: {sorted(sa[eid])} vs {got}")
        fa = {f.bullet_id for f in base.result.tailored.flagged()}
        fb = {f.bullet_id for f in other.result.tailored.flagged()}
        if fa != fb:
            out.append(f"  flagged lines differ: {sorted(fa)} vs {sorted(fb)}")
        if len(out) and out[-1].startswith("DIFFERENCES"):
            out.append("  none: identical requirements, statuses, selection and flags")
    if any(r.cached for r in runs):
        out += ["", "note: cached calls took no time, so timings understate those models"]
    return "\n".join(out)
