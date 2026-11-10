"""`compare`: the same job through several models, to choose a profile by measurement."""

from __future__ import annotations

import re
from collections.abc import Sequence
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


def _terms(m: RequirementMatch) -> str:
    return ",".join(sorted(_norm(t) for t in m.requirement.terms))


def pair_requirements(
    a: Sequence[RequirementMatch], b: Sequence[RequirementMatch]
) -> tuple[list[tuple[RequirementMatch, RequirementMatch]], list[RequirementMatch],
           list[RequirementMatch]]:
    """Match requirements across two models by the posting quote they cite.

    A quote that yields exactly one requirement on each side pairs directly, even if the models
    chose different skill terms. A quote shared by several requirements ("Python and Rust")
    pairs them by terms, falling back to wording."""
    def group(ms: Sequence[RequirementMatch]) -> dict[str, list[RequirementMatch]]:
        out: dict[str, list[RequirementMatch]] = {}
        for m in ms:
            out.setdefault(_norm(m.requirement.quote), []).append(m)
        return out

    ga, gb = group(a), group(b)
    pairs: list[tuple[RequirementMatch, RequirementMatch]] = []
    only_a: list[RequirementMatch] = []
    only_b: list[RequirementMatch] = []
    for q in dict.fromkeys([*ga, *gb]):
        la, lb = ga.get(q, []), gb.get(q, [])
        if len(la) == 1 and len(lb) == 1:
            pairs.append((la[0], lb[0]))
            continue
        left = list(lb)
        for m in la:
            key = _terms(m) or _norm(m.requirement.text)
            hit = next((x for x in left if (_terms(x) or _norm(x.requirement.text)) == key), None)
            if hit:
                left.remove(hit)
                pairs.append((m, hit))
            else:
                only_a.append(m)
        only_b += left
    return pairs, only_a, only_b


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
        pairs, only_a, only_b = pair_requirements(base.result.match.matches,
                                                  other.result.match.matches)  # fmt: skip
        out += [f"  only {base.model} found: {m.requirement.text}" for m in only_a]
        out += [f"  only {other.model} found: {m.requirement.text}" for m in only_b]
        for x, y in pairs:
            label = x.requirement.text[:70]
            if x.status != y.status:
                out.append(f"  status differs for '{label}': {x.status} vs {y.status}")
            elif _terms(x) != _terms(y):
                out.append(f"  skill terms differ for '{label}': "
                           f"[{_terms(x)}] vs [{_terms(y)}]")  # fmt: skip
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
