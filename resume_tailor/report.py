"""`review`: what needs your eyes before you submit. Pure: state dict in, text out."""

from __future__ import annotations

from typing import Any


def review_text(state: dict[str, Any], out_dir: str = "") -> str:
    p = state["posting"]
    lines = [f"{p['title']} @ {p['company']}  [{p['source']}]  model {state['model']}", ""]
    reqs = state.get("requirements", [])
    kinds = ("covered", "partial", "gap", "review")
    counts = {s: sum(1 for r in reqs if r["status"] == s) for s in kinds}
    lines.append("  ".join(f"{k}: {v}" for k, v in counts.items()))

    if state.get("deal_breakers"):
        lines += ["", "DEAL-BREAKERS? check before applying:"]
        lines += [f"  - {d}" for d in state["deal_breakers"]]

    gaps = [r for r in reqs if r["status"] == "gap"]
    lines += ["", f"GAPS ({len(gaps)}): required by the posting, not in your resume"]
    lines += [f"  - {r['text']}" for r in gaps] or ["  none"]

    partial = [r for r in reqs if r["status"] == "partial"]
    if partial:
        lines += ["", f"PARTIAL ({len(partial)})"]
        for r in partial:
            lines.append(f"  - {r['text']}")
            lines += [f"      {n}" for n in r["notes"]]

    unscored = [r for r in reqs if r["status"] == "review"]
    if unscored:
        lines += ["", f"YOUR CALL ({len(unscored)}): the tool cannot judge these"]
        lines += [f"  - {r['text']}" for r in unscored]

    flagged = state.get("flagged", [])
    lines += ["", f"FLAGGED LINES ({len(flagged)})"]
    if not flagged:
        lines.append("  none: every bullet is your own wording or a verified rewrite")
    for f in flagged:
        status = "ACCEPTED by you" if f["status"] == "accepted" else "rejected, original kept"
        lines.append(f"  {f['bullet_id']} ({status})")
        lines.append(f"      original: {f['original']}")
        lines.append(f"      rewrite:  {f['proposal']}")
        for x in f["findings"]:
            lines.append(f"      {x['severity']}: {x['kind']} '{x['claim']}': {x['detail']}")
    if any(f["status"] == "rejected-rewrite" for f in flagged):
        ids = ",".join(f["bullet_id"] for f in flagged if f["status"] == "rejected-rewrite")
        lines.append(f"  To use a rewrite anyway: rerun tailor with --accept {ids}")

    letter = state.get("letter")
    if letter:
        lines += ["", f"COVER LETTER: {letter['words']} words"]
        for r in letter["removed"]:
            lines.append(f"  removed: {r['sentence']}")
            lines += [f"      {x['kind']} '{x['claim']}': {x['detail']}" for x in r["findings"]]
        lines += [f"  style: cliche still present: {c}" for c in letter["cliches"]]
        if not letter["removed"] and not letter["cliches"]:
            lines.append("  every sentence verified against your bullets")
    sugg = [r for r in reqs if r["suggestions"]]
    if sugg:
        lines += ["", "MODEL SUGGESTIONS (unverified, for you to judge)"]
        for r in sugg:
            lines.append(f"  {r['text']}")
            lines += [f"      {s['bullet_id']}: {s['reason']}" for s in r["suggestions"]]
    if out_dir:
        lines += ["", f"Files: {out_dir}  ({', '.join(state['files'])})"]
    return "\n".join(lines)
