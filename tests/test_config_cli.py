from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from resume_tailor.cli import main
from resume_tailor.config import ConfigError, load_config, parse_config

FIX = Path(__file__).parent / "fixtures"


def cfg_from(text: str, tmp_path: Path):  # type: ignore[no-untyped-def]
    p = tmp_path / "config.yaml"
    p.write_text(text, encoding="utf-8")
    return load_config(p)


def test_defaults_and_profile_presets(tmp_path: Path) -> None:
    assert cfg_from("{}", tmp_path).llm.model == "qwen3:14b"
    light = cfg_from("llm: {profile: light}", tmp_path).llm
    assert (light.model, light.num_ctx) == ("qwen3:4b", 4096)
    assert cfg_from("llm: {profile: balanced}", tmp_path).llm.model == "qwen3:8b"


def test_explicit_keys_override_profile(tmp_path: Path) -> None:
    llm = cfg_from("llm: {profile: light, model: qwen3:8b, num_ctx: 2048}", tmp_path).llm
    assert (llm.model, llm.num_ctx, llm.timeout_seconds) == ("qwen3:8b", 2048, 600.0)


def test_paths_resolve_against_config_dir(tmp_path: Path) -> None:
    c = cfg_from("resume: r/m.yaml\noutput_dir: /abs/out", tmp_path)
    assert c.resume == (tmp_path / "r" / "m.yaml").resolve()
    assert c.output_dir == Path("/abs/out")


@pytest.mark.parametrize(
    ("text", "msg"),
    [
        ("llm: {profile: huge}", "llm.profile"),
        ("llm: {temperature: 2}", "temperature"),
        ("llm: {num_ctx: 10}", "num_ctx"),
        ("llm: {num_ctx: abc}", "bad value"),
        ("jobpoller: {command: []}", "jobpoller.command"),
        ("[1]", "mapping"),
    ],
)
def test_bad_config(text: str, msg: str, tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match=msg):
        cfg_from(text, tmp_path)


def test_jobpoller_config_path(tmp_path: Path) -> None:
    c = cfg_from("jobpoller: {config: ../jp/config.yaml}", tmp_path)
    assert c.jobpoller_config == (tmp_path / "../jp/config.yaml").resolve()
    assert cfg_from("{}", tmp_path).jobpoller_config is None


def test_missing_config_points_to_init(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="init"):
        load_config(tmp_path / "nope.yaml")
    assert parse_config(None, tmp_path / "c.yaml").rephrase is False


def ollama(models: list[str] | None) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if models is None:
            raise httpx.ConnectError("refused")
        assert request.url.path == "/api/tags"
        return httpx.Response(200, json={"models": [{"name": m} for m in models]})

    return httpx.Client(transport=httpx.MockTransport(handler))


def setup(tmp_path: Path, extra: str = "") -> Path:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        f"resume: {FIX / 'sample_resume.yaml'}\njobpoller: {{command: [python3]}}\n{extra}",
        encoding="utf-8",
    )
    return cfg


def test_init_ready(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = setup(tmp_path)
    assert main(["init", "-c", str(cfg)], ollama(["qwen3:14b"])) == 0
    out = capsys.readouterr().out
    assert "[ok  ] master resume" in out and "[ok  ] model qwen3:14b" in out


def test_init_reports_missing_model_with_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = setup(tmp_path, "llm: {profile: light}\n")
    assert main(["init", "-c", str(cfg)], ollama(["qwen3:14b"])) == 1
    assert "ollama pull qwen3:4b" in capsys.readouterr().out


def test_init_ollama_down_and_missing_resume(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        "resume: nope.yaml\njobpoller: {command: [no-such-jobpoller-binary]}\n", encoding="utf-8"
    )
    assert main(["init", "-c", str(cfg)], ollama(None)) == 1
    out = capsys.readouterr().out
    assert "ollama serve" in out and "resume-tailor import" in out
    assert "[warn] jobpoller command" in out  # optional: never fails init


def test_init_creates_config_with_profile(tmp_path: Path) -> None:
    cfg = tmp_path / "config.yaml"
    main(["init", "-c", str(cfg), "--profile", "light"], ollama([]))
    assert load_config(cfg).llm.profile == "light"


def test_posting_from_file_and_url(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = setup(tmp_path)
    f = tmp_path / "job.txt"
    f.write_text("Need Python.", encoding="utf-8")
    assert main(["posting", "-c", str(cfg), "--file", str(f), "--company", "Acme"], ollama([])) == 0
    assert "Need Python." in capsys.readouterr().out

    board = (FIX / "ashby_board.json").read_bytes()
    jid = json.loads(board)["jobs"][1]["id"]
    c = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, content=board)))
    url = f"https://jobs.ashbyhq.com/hooli/{jid}"
    assert main(["posting", "-c", str(cfg), "--url", url], c) == 0
    assert "[ashby]" in capsys.readouterr().out


def test_posting_error_is_clean(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    cfg = setup(tmp_path)
    argv = ["posting", "-c", str(cfg), "--url", "https://linkedin.com/jobs/1"]
    assert main(argv, ollama([])) == 1
    assert "--file" in capsys.readouterr().err


def chat_client(reply: dict[str, object]) -> tuple[httpx.Client, list[int]]:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"  # nothing but local Ollama
        calls.append(1)
        lines = [
            json.dumps({"message": {"content": json.dumps(reply)}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        return httpx.Response(200, content="\n".join(lines).encode())

    return httpx.Client(transport=httpx.MockTransport(handler)), calls


def test_match_command_end_to_end_and_cached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = setup(tmp_path, f"cache_dir: {tmp_path / 'cache'}\n")
    posting = tmp_path / "job.txt"
    posting.write_text(
        "Requirements:\n- 3+ years of Python\n- Experience with Rust\nUS citizens only.\n",
        encoding="utf-8",
    )
    reply = {
        "seniority": "mid", "responsibilities": [], "keywords": [],
        "requirements": [
            {"text": "Python", "quote": "3+ years of Python", "level": "must",
             "category": "skill", "terms": ["Python"], "years": 3},
            {"text": "Rust", "quote": "Experience with Rust", "level": "must",
             "category": "skill", "terms": ["Rust"], "years": 0},
            {"text": "Kubernetes", "quote": "Experience with Kubernetes", "level": "must",
             "category": "skill", "terms": ["Kubernetes"], "years": 0},
        ],
    }  # fmt: skip
    client, calls = chat_client(reply)
    argv = ["match", "-c", str(cfg), "--file", str(posting), "--company", "Acme"]
    assert main(argv, client) == 0
    out = capsys.readouterr().out
    assert "[COVERED] r1" in out and "[GAP    ] r2" in out
    assert "dropped (quote not in posting): Kubernetes" in out
    assert "DEAL-BREAKER? US citizens only." in out
    assert len(calls) == 1
    assert main(argv, client) == 0  # same posting + resume + model: served from cache
    assert len(calls) == 1
    assert "1 cached" in capsys.readouterr().out


def multi_client(replies: dict[str, dict[str, object]]) -> httpx.Client:
    """Fake Ollama that picks a reply by the first property name in the requested schema."""

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/chat"
        body = json.loads(request.content)
        key = next(iter(body["format"]["properties"]))
        lines = [
            json.dumps({"message": {"content": json.dumps(replies[key])}, "done": False}),
            json.dumps({"message": {"content": ""}, "done": True}),
        ]
        return httpx.Response(200, content="\n".join(lines).encode())

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_tailor_command_select_only_with_letter(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = setup(tmp_path, f"cache_dir: {tmp_path / 'cache'}\n")
    posting = tmp_path / "job.txt"
    posting.write_text("We need 3+ years of Python and Rust. US citizens only.", encoding="utf-8")
    reqs = [
        {"text": "Python", "quote": "3+ years of Python", "level": "must", "category": "skill",
         "terms": ["Python"], "years": 3, "alternatives": False},
        {"text": "Rust", "quote": "years of Python and Rust", "level": "must", "category": "skill",
         "terms": ["Rust"], "years": 0, "alternatives": False},
    ]  # fmt: skip
    client = multi_client({
        "seniority": {"seniority": "mid", "responsibilities": ["Build services"], "keywords": [],
                      "requirements": reqs},
        "paragraphs": {"paragraphs": [
            "Acme's role needs Python. I built FastAPI microservices handling 2M requests per day "
            "on PostgreSQL. I managed 10 engineers."]},
        "sentence": {"sentence": ""},  # nothing to repair it with
    })  # fmt: skip
    argv = ["tailor", "-c", str(cfg), "--file", str(posting), "--company", "Acme"]
    assert main(argv, client) == 0
    out = capsys.readouterr().out
    assert "select-only" in out
    assert "DEAL-BREAKERS?" in out and "US citizens only." in out
    assert "GAPS (1)" in out and "Rust" in out
    assert "removed: I managed 10 engineers." in out
    d = next((tmp_path / "output").iterdir())
    assert sorted(f.name for f in d.iterdir()) == [
        "cover_letter.md", "cover_letter.pdf", "match.md", "resume.md", "resume.pdf", "state.json",
    ]
    assert "managed 10 engineers" not in (d / "cover_letter.md").read_text(encoding="utf-8")
    assert "# Jordan Example" in (d / "resume.md").read_text(encoding="utf-8")
    assert (d / "resume.pdf").read_bytes().startswith(b"%PDF")
    assert main(["review", str(d)], client) == 0
    assert "GAPS (1)" in capsys.readouterr().out
