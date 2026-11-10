from __future__ import annotations

import json
import subprocess
from collections.abc import Sequence
from pathlib import Path

import httpx
import pytest

from resume_tailor.sources import (
    SourceError,
    html_to_text,
    parse_ats_url,
    parse_show_json,
    posting_from_file,
    posting_from_jobpoller,
    posting_from_url,
)

FIX = Path(__file__).parent / "fixtures"


def fixture(name: str) -> bytes:
    return (FIX / name).read_bytes()


def client(routes: dict[str, bytes], seen: list[str] | None = None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(str(request.url))
        body = routes.get(str(request.url))
        if body is None:
            return httpx.Response(404)
        return httpx.Response(200, content=body, headers={"content-type": "application/json"})

    return httpx.Client(transport=httpx.MockTransport(handler))


# --- URL parsing ---


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://job-boards.greenhouse.io/gitlab/jobs/86", ("greenhouse", "gitlab", "86")),
        ("https://boards.greenhouse.io/acme/jobs/123?gh_src=x", ("greenhouse", "acme", "123")),
        ("https://jobs.lever.co/palantir/abc-123/apply", ("lever", "palantir", "abc-123")),
        ("https://jobs.ashbyhq.com/ramp/uuid-1/application", ("ashby", "ramp", "uuid-1")),
    ],
)  # fmt: skip
def test_parse_ats_url(url: str, expected: tuple[str, str, str]) -> None:
    ref = parse_ats_url(url)
    assert (ref.ats, ref.slug, ref.job_id) == expected


@pytest.mark.parametrize(
    "url",
    [
        "https://www.linkedin.com/jobs/view/123",
        "https://acme.com/careers?gh_jid=123",
        "https://boards.greenhouse.io/acme",
        "not a url",
    ],
)
def test_parse_ats_url_rejects_unsupported(url: str) -> None:
    with pytest.raises(SourceError, match="--file"):
        parse_ats_url(url)


# --- HTML -> text ---


def test_html_to_text_lists_and_entities() -> None:
    src = "<p>Hi&nbsp;there</p><ul><li>One</li><li>Two &amp; three</li></ul><script>x()</script>"
    out = html_to_text(src)
    assert out == "Hi there\n\n- One\n- Two & three"
    assert "x()" not in out


def test_html_to_text_handles_double_escaped_greenhouse() -> None:
    assert html_to_text("&lt;p&gt;Hello &amp;amp; bye&lt;/p&gt;") == "Hello & bye"


# --- ATS fetchers ---


def test_greenhouse() -> None:
    seen: list[str] = []
    api = "https://boards-api.greenhouse.io/v1/boards/gitlab/jobs/8636648002"
    c = client({api: fixture("greenhouse_job.json")}, seen)
    p = posting_from_url("https://job-boards.greenhouse.io/gitlab/jobs/8636648002", c)
    assert p.source == "greenhouse" and p.company == "GitLab" and p.ref == "8636648002"
    assert "<" not in p.description and "&lt;" not in p.description
    assert len(p.description) > 500
    assert seen == [api]


def test_lever_stitches_lists_into_description() -> None:
    data = json.loads(fixture("lever_job.json"))
    jid = data["id"]
    c = client({f"https://api.lever.co/v0/postings/palantir/{jid}": fixture("lever_job.json")})
    p = posting_from_url(f"https://jobs.lever.co/palantir/{jid}/apply", c)
    assert p.source == "lever" and p.company == "Palantir"
    first_list = data["lists"][0]["text"]
    assert first_list in p.description
    assert "<li>" not in p.description


def test_ashby_picks_job_from_board() -> None:
    board = json.loads(fixture("ashby_board.json"))
    jid = board["jobs"][1]["id"]
    c = client({"https://api.ashbyhq.com/posting-api/job-board/ramp": fixture("ashby_board.json")})
    p = posting_from_url(f"https://jobs.ashbyhq.com/ramp/{jid}", c)
    assert p.source == "ashby" and p.title == board["jobs"][1]["title"].strip()
    assert p.description.startswith(board["jobs"][1]["descriptionPlain"].strip()[:30])


def test_missing_job_gives_actionable_error() -> None:
    c = client({"https://api.ashbyhq.com/posting-api/job-board/ramp": fixture("ashby_board.json")})
    with pytest.raises(SourceError, match="--file"):
        posting_from_url("https://jobs.ashbyhq.com/ramp/nope", c)
    with pytest.raises(SourceError, match="not found"):
        posting_from_url("https://jobs.lever.co/palantir/zzz", c)


def test_http_error_status() -> None:
    c = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    with pytest.raises(SourceError, match="HTTP 500"):
        posting_from_url("https://jobs.lever.co/palantir/zzz", c)


# --- file ---


def test_posting_from_file(tmp_path: Path) -> None:
    f = tmp_path / "backend-engineer.txt"
    f.write_text("  We need Python.\n", encoding="utf-8")
    p = posting_from_file(f, company="Acme")
    assert (p.company, p.title, p.description, p.source) == (
        "Acme", "backend engineer", "We need Python.", "file",
    )  # fmt: skip
    empty = tmp_path / "e.txt"
    empty.write_text("\n", encoding="utf-8")
    with pytest.raises(SourceError, match="empty"):
        posting_from_file(empty)
    with pytest.raises(SourceError, match="cannot read"):
        posting_from_file(tmp_path / "missing.txt")


# --- jobpoller contract ---

SHOW = {
    "schema_version": 1, "id": 7, "status": "new", "company": "Acme", "title": "Backend Engineer",
    "url": "https://jobs.lever.co/acme/1", "source": "lever", "location": "Remote",
    "posted_at": None, "first_seen": "2026-11-09", "fit": 80, "keyword_score": 30,
    "summary": "good", "red_flags": [], "description": "Build things in Python.",
}  # fmt: skip


def test_parse_show_json_ok() -> None:
    p = parse_show_json(json.dumps(SHOW))
    assert (p.company, p.title) == ("Acme", "Backend Engineer")
    assert (p.source, p.ref) == ("jobpoller:lever", "7")
    assert p.description == "Build things in Python."


def test_parse_show_json_rejects_unknown_schema_and_empty_description() -> None:
    with pytest.raises(SourceError, match="schema_version 2"):
        parse_show_json(json.dumps({**SHOW, "schema_version": 2}))
    with pytest.raises(SourceError, match="--url or --file"):
        parse_show_json(json.dumps({**SHOW, "description": "  "}))
    with pytest.raises(SourceError, match="JSON"):
        parse_show_json("garbage")


def test_posting_from_jobpoller_runs_show_and_reports_failures() -> None:
    calls: list[Sequence[str]] = []

    def ok(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(SHOW), "")

    p = posting_from_jobpoller(7, ("jobpoller",), Path("c.yaml"), ok)
    assert p.ref == "7"
    # --config must follow the subcommand: it is a per-subcommand option in jobpoller
    assert calls == [["jobpoller", "show", "7", "--json", "--config", "c.yaml"]]

    def bad(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(cmd, 1, "", "error: no job with id 9\n")

    with pytest.raises(SourceError) as exc:
        posting_from_jobpoller(9, runner=bad)
    assert str(exc.value) == "no job with id 9"

    def missing(cmd: Sequence[str]) -> subprocess.CompletedProcess[str]:
        raise FileNotFoundError("jobpoller")

    with pytest.raises(SourceError, match="could not run"):
        posting_from_jobpoller(1, runner=missing)


def test_jobpoller_slug_company_is_shown_as_a_name() -> None:
    assert parse_show_json(json.dumps({**SHOW, "company": "supabase"})).company == "Supabase"
    assert parse_show_json(json.dumps({**SHOW, "company": "iRobot"})).company == "iRobot"
