"""Posting source adapters. Every adapter returns a `Posting`; nothing else leaks out.

Network: only the public, unauthenticated ATS endpoints jobpoller already uses.
jobpoller itself is consumed through its `show --json` contract, never its database.
"""

from __future__ import annotations

import html
import json
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlparse

import httpx

from .models import Posting


class SourceError(RuntimeError):
    """A posting could not be obtained; the message says what to try instead."""


# --- HTML -> text ---------------------------------------------------------------------------

_BLOCK = {"p", "div", "br", "ul", "ol", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "section"}


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style"):
            self._skip += 1
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style"):
            self._skip = max(0, self._skip - 1)
        elif tag in _BLOCK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            self.parts.append(data)


def html_to_text(raw: str) -> str:
    """HTML (possibly entity-escaped a second time, as Greenhouse sends it) -> plain text."""
    if "&lt;" in raw and "<" not in raw:
        raw = html.unescape(raw)
    p = _TextExtractor()
    p.feed(raw)
    p.close()
    text = "".join(p.parts).replace("\xa0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


# --- ATS URLs -------------------------------------------------------------------------------


@dataclass(frozen=True)
class AtsRef:
    ats: str  # greenhouse | lever | ashby
    slug: str
    job_id: str


def parse_ats_url(url: str) -> AtsRef:
    """Derive (ats, board slug, job id) from an apply/posting link."""
    u = urlparse(url.strip())
    host = (u.hostname or "").lower()
    parts = [p for p in u.path.split("/") if p]
    if host.endswith("greenhouse.io"):
        # job-boards.greenhouse.io/<slug>/jobs/<id>  or  boards.greenhouse.io/<slug>/jobs/<id>
        if len(parts) >= 3 and parts[1] == "jobs" and parts[2].isdigit():
            return AtsRef("greenhouse", parts[0], parts[2])
        # embedded boards: ...?gh_jid=<id> carries no slug; cannot resolve
    elif host == "jobs.lever.co" and len(parts) >= 2:
        return AtsRef("lever", parts[0], parts[1])
    elif host == "jobs.ashbyhq.com" and len(parts) >= 2:
        return AtsRef("ashby", parts[0], parts[1])
    raise SourceError(
        f"can't derive a Greenhouse/Lever/Ashby job from {url!r}. "
        "Save the posting text to a file and use --file instead."
    )


def _get_json(client: httpx.Client, url: str) -> object:
    try:
        r = client.get(url, timeout=30)
    except httpx.HTTPError as e:
        raise SourceError(f"request to {url} failed: {e}") from e
    if r.status_code == 404:
        raise SourceError("posting not found (it may have been taken down); try --file")
    if r.status_code != 200:
        raise SourceError(f"{url} returned HTTP {r.status_code}")
    try:
        return r.json()
    except ValueError as e:
        raise SourceError(f"{url} did not return JSON") from e


def _obj(v: object, what: str) -> dict[str, object]:
    if not isinstance(v, dict):
        raise SourceError(f"unexpected {what} response shape")
    return v


def _s(v: object) -> str:
    return v.strip() if isinstance(v, str) else ""


def _display(slug: str) -> str:
    """Board slugs are lowercase ids; show them as names (the ATS gives no company field)."""
    return slug.replace("-", " ").replace("_", " ").title() if slug.islower() else slug


def _greenhouse(client: httpx.Client, ref: AtsRef) -> Posting:
    d = _obj(
        _get_json(client, f"https://boards-api.greenhouse.io/v1/boards/{ref.slug}/jobs/{ref.job_id}"),
        "Greenhouse",
    )
    loc = d.get("location")
    return Posting(
        company=_s(d.get("company_name")) or _display(ref.slug),
        title=_s(d.get("title")),
        description=html_to_text(_s(d.get("content"))),
        url=_s(d.get("absolute_url")),
        source="greenhouse",
        location=_s(_obj(loc, "location").get("name")) if isinstance(loc, dict) else "",
        ref=ref.job_id,
    )


def _lever(client: httpx.Client, ref: AtsRef) -> Posting:
    url = f"https://api.lever.co/v0/postings/{ref.slug}/{ref.job_id}"
    d = _obj(_get_json(client, url), "Lever")
    # Requirements usually live in `lists`, not the description: stitch every section together.
    sections = [_s(d.get("descriptionPlain")) or html_to_text(_s(d.get("description")))]
    lists = d.get("lists")
    for item in lists if isinstance(lists, list) else []:
        if isinstance(item, dict):
            sections.append(f"{_s(item.get('text'))}\n{html_to_text(_s(item.get('content')))}")
    sections.append(_s(d.get("additionalPlain")) or html_to_text(_s(d.get("additional"))))
    cats = d.get("categories")
    return Posting(
        company=_display(ref.slug),
        title=_s(d.get("text")),
        description="\n\n".join(s.strip() for s in sections if s.strip()),
        url=_s(d.get("hostedUrl")),
        source="lever",
        location=_s(cats.get("location")) if isinstance(cats, dict) else "",
        ref=ref.job_id,
    )


def _ashby(client: httpx.Client, ref: AtsRef) -> Posting:
    # Ashby has no per-job endpoint: fetch the board listing and pick the job.
    d = _obj(
        _get_json(client, f"https://api.ashbyhq.com/posting-api/job-board/{ref.slug}"), "Ashby"
    )
    jobs = d.get("jobs")
    for j in jobs if isinstance(jobs, list) else []:
        if isinstance(j, dict) and j.get("id") == ref.job_id:
            return Posting(
                company=_display(ref.slug),
                title=_s(j.get("title")),
                description=_s(j.get("descriptionPlain"))
                or html_to_text(_s(j.get("descriptionHtml"))),
                url=_s(j.get("jobUrl")),
                source="ashby",
                location=_s(j.get("location")),
                ref=ref.job_id,
            )
    raise SourceError("posting not found on the Ashby board (taken down?); try --file")


_FETCHERS: dict[str, Callable[[httpx.Client, AtsRef], Posting]] = {
    "greenhouse": _greenhouse,
    "lever": _lever,
    "ashby": _ashby,
}


def posting_from_url(url: str, client: httpx.Client) -> Posting:
    ref = parse_ats_url(url)
    p = _FETCHERS[ref.ats](client, ref)
    if not p.description.strip():
        raise SourceError("the posting has no description text; try --file")
    return p


# --- plain text file ------------------------------------------------------------------------


def posting_from_file(path: Path, company: str = "", title: str = "") -> Posting:
    try:
        text = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise SourceError(f"cannot read {path}: {e}") from e
    if not text:
        raise SourceError(f"{path} is empty")
    return Posting(
        company=company or "unknown-company",
        title=title or path.stem.replace("-", " ").replace("_", " "),
        description=text,
        source="file",
    )


# --- jobpoller `show --json` contract -------------------------------------------------------

SUPPORTED_SHOW_SCHEMAS = frozenset({1})

Runner = Callable[[Sequence[str]], "subprocess.CompletedProcess[str]"]


def _run(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)


def parse_show_json(raw: str) -> Posting:
    """Pure: validate jobpoller's `show --json` payload and normalize it."""
    try:
        d = json.loads(raw)
    except ValueError as e:
        raise SourceError("jobpoller show did not print JSON") from e
    if not isinstance(d, dict):
        raise SourceError("jobpoller show returned an unexpected payload")
    version = d.get("schema_version")
    if version not in SUPPORTED_SHOW_SCHEMAS:
        raise SourceError(
            f"jobpoller show schema_version {version!r} is not supported "
            f"(supported: {sorted(SUPPORTED_SHOW_SCHEMAS)}); update resume-tailor"
        )
    desc = _s(d.get("description")).strip()
    if not desc:
        raise SourceError(
            "jobpoller has no posting text for this job (queued before it kept descriptions?); "
            "use --url or --file"
        )
    return Posting(
        company=_display(_s(d.get("company"))),
        title=_s(d.get("title")),
        description=desc,
        url=_s(d.get("url")),
        source=f"jobpoller:{_s(d.get('source'))}",
        location=_s(d.get("location")),
        ref=str(d.get("id", "")),
    )


def posting_from_jobpoller(
    job_id: int,
    command: Sequence[str] = ("jobpoller",),
    config: Path | None = None,
    runner: Runner = _run,
) -> Posting:
    # jobpoller's --config is a per-subcommand option, so it goes after `show`.
    cmd = [*command, "show", str(job_id), "--json"]
    if config is not None:
        cmd += ["--config", str(config)]
    try:
        proc = runner(cmd)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise SourceError(f"could not run {' '.join(cmd)}: {e}") from e
    if proc.returncode != 0:
        msg = proc.stderr.strip().removeprefix("error:").strip()
        raise SourceError(msg or f"{' '.join(cmd)} exited {proc.returncode}")
    return parse_show_json(proc.stdout)
