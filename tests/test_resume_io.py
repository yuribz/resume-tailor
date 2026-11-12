from __future__ import annotations

from pathlib import Path

import pytest

from resume_tailor.resume_io import ResumeError, load_resume, parse_resume

SAMPLE = Path(__file__).parent / "fixtures" / "sample_resume.yaml"


def test_sample_loads_and_indexes_bullets() -> None:
    r = load_resume(SAMPLE)
    assert r.contact.name == "Jordan Example"
    assert r.experience[0].end == "present"
    b = r.bullet("acme-2")
    assert b is not None and "team of 3" in b.text
    assert {x.id for x in r.all_bullets()} == {
        "acme-1", "acme-2", "acme-3", "initech-1", "logtail-1",
    }  # fmt: skip
    assert r.bullet("nope") is None


def base() -> dict[str, object]:
    return {"contact": {"name": "X"}}


def test_missing_contact_name() -> None:
    with pytest.raises(ResumeError, match=r"contact\.name"):
        parse_resume({"contact": {}})


def test_duplicate_ids_across_sections() -> None:
    raw = {
        **base(),
        "experience": [
            {"id": "a", "role": "r", "company": "c", "start": "2020", "end": "2021",
             "bullets": [{"id": "dup", "text": "t"}]},
        ],
        "projects": [{"id": "p", "name": "n", "bullets": [{"id": "dup", "text": "t"}]}],
    }  # fmt: skip
    with pytest.raises(ResumeError, match="duplicate id 'dup'"):
        parse_resume(raw)


@pytest.mark.parametrize("bad", ["June 2020", "2020-13", "20"])
def test_bad_dates_rejected(bad: str) -> None:
    raw = {**base(), "experience": [
        {"id": "a", "role": "r", "company": "c", "start": bad, "end": "present"}]}  # fmt: skip
    with pytest.raises(ResumeError, match=r"experience\[0\]\.start"):
        parse_resume(raw)


def test_experience_requires_end() -> None:
    raw = {**base(), "experience": [{"id": "a", "role": "r", "company": "c", "start": "2020"}]}
    with pytest.raises(ResumeError, match="present"):
        parse_resume(raw)


def test_bad_id_format_and_non_mapping() -> None:
    with pytest.raises(ResumeError, match="lowercase"):
        parse_resume({**base(), "projects": [{"id": "Bad Id", "name": "n"}]})
    with pytest.raises(ResumeError, match="expected a mapping"):
        parse_resume([1, 2])


def test_invalid_yaml_and_missing_file(tmp_path: Path) -> None:
    f = tmp_path / "r.yaml"
    f.write_text("contact: [unclosed", encoding="utf-8")
    with pytest.raises(ResumeError, match="invalid YAML"):
        load_resume(f)
    with pytest.raises(ResumeError, match="cannot read"):
        load_resume(tmp_path / "missing.yaml")


def test_aliases_parse_same_and_related() -> None:
    r = load_resume(SAMPLE)
    assert [(a.kind, a.terms) for a in r.aliases] == [
        ("same", ("PostgreSQL", "Pg", "Postgres DB")),
        ("related", ("event-driven", "pipelines")),
    ]


@pytest.mark.parametrize("bad", [["only-one"], [["a", "b"], "c"], [{"other": ["a", "b"]}], "x"])
def test_bad_aliases(bad: object) -> None:
    with pytest.raises(ResumeError, match="aliases"):
        parse_resume({"contact": {"name": "X"}, "aliases": bad})


def test_duplicate_top_level_key_is_an_error_not_silent_data_loss(tmp_path: Path) -> None:
    f = tmp_path / "r.yaml"
    f.write_text(
        "contact: {name: A}\n"
        "experience: []\n"
        "projects:\n"
        "  - {id: a, name: A, bullets: []}\n"
        "projects:\n"
        "  - {id: b, name: B, bullets: []}\n",
        encoding="utf-8",
    )
    with pytest.raises(ResumeError, match="duplicate key 'projects'"):
        load_resume(f)
