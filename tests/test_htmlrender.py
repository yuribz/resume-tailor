from __future__ import annotations

import dataclasses
import re
from pathlib import Path

import pytest

from resume_tailor.config import parse_config
from resume_tailor.htmlrender import (
    TemplateError,
    context,
    find_template,
    fingerprint,
    render_fitted,
    render_html,
)
from resume_tailor.outputs import write_outputs
from resume_tailor.pipeline import Options
from resume_tailor.render import RESUME_LAYOUTS
from resume_tailor.resume_io import load_resume
from tests.test_outputs import SAMPLE, result

pytest.importorskip("jinja2")
weasy = pytest.importorskip("weasyprint")

@pytest.fixture(scope="module")
def tailored():  # type: ignore[no-untyped-def]
    return result(load_resume(SAMPLE)).tailored


def repeated(t, n):  # type: ignore[no-untyped-def]
    return dataclasses.replace(t, roles=t.roles * n)


def test_builtin_user_and_path_templates_resolve(tmp_path: Path) -> None:
    assert find_template("modern", tmp_path / "none").name == "modern"
    mine = tmp_path / "mine"
    mine.mkdir()
    (mine / "resume.html").write_text("<p>{{ name }}</p>", encoding="utf-8")
    assert find_template("mine", tmp_path) == mine.resolve()
    assert find_template(str(mine), tmp_path / "elsewhere") == mine.resolve()
    with pytest.raises(TemplateError, match="not found"):
        find_template("nope", tmp_path)


def test_template_sees_only_verified_text_and_is_escaped(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    t = dataclasses.replace(
        tailored,
        summary="<script>alert(1)</script> & more",
    )
    html = render_html(t, find_template("modern", tmp_path))
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    for r in t.roles:
        for b in r.bullets:
            assert b.text.replace("&", "&amp;") in html or b.text in html
    # the template cannot introduce a bullet that is not in the tailored resume
    visible = re.sub(r"<style>.*?</style>", "", html, flags=re.S)
    assert "Terraform" not in visible


def test_template_typos_fail_loudly(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    d = tmp_path / "bad"
    d.mkdir()
    (d / "resume.html").write_text("{{ nmae }}", encoding="utf-8")
    with pytest.raises(TemplateError):
        render_html(tailored, d)


def test_fingerprint_changes_when_template_is_edited(tmp_path: Path) -> None:
    d = tmp_path / "t"
    d.mkdir()
    (d / "resume.html").write_text("{{ name }}", encoding="utf-8")
    (d / "style.css").write_text("a{}", encoding="utf-8")
    before = fingerprint(d)
    (d / "style.css").write_text("a{color:red}", encoding="utf-8")
    assert fingerprint(d) != before


def test_builtin_template_is_one_page_and_has_a_text_layer(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    html, pdf, pages = render_fitted(tailored, find_template("modern", tmp_path))
    assert pages == 1 and pdf.startswith(b"%PDF")
    assert "--scale:1.0;" in html  # short resume keeps the roomy layout
    assert "2M requests per day" in html


def test_long_resume_shrinks_via_css_variables_without_losing_content(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    tpl = find_template("modern", tmp_path)
    t = repeated(tailored, 5)
    full = render_html(t, tpl, RESUME_LAYOUTS[0])
    from resume_tailor.htmlrender import html_to_pdf

    assert html_to_pdf(full, tpl)[1] > 1
    html, _, pages = render_fitted(t, tpl)
    assert pages == 1
    assert html.count("Acme Corp") == full.count("Acme Corp")
    assert "--scale:1.0;" not in html  # a tighter layout was chosen


def test_template_that_ignores_the_knobs_reports_overflow(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    d = tmp_path / "rigid"
    d.mkdir()
    (d / "resume.html").write_text(
        "<style>{{ css }} body{font-size:12pt}</style>"
        "{% for r in roles %}{% for b in r.bullets %}<p>{{ b }}</p>{% endfor %}{% endfor %}",
        encoding="utf-8",
    )
    _, _, pages = render_fitted(repeated(tailored, 12), d)
    assert pages > 1


def test_write_outputs_with_template_adds_html_and_pdf(tailored, tmp_path: Path) -> None:  # type: ignore[no-untyped-def]
    resume = load_resume(SAMPLE)
    tpl = find_template("modern", tmp_path)
    out, names = write_outputs(tmp_path / "o", result(resume), resume, "k", "m", Options(), tpl)
    assert "resume.html" in names and (out / "resume.pdf").read_bytes().startswith(b"%PDF")
    plain, plain_names = write_outputs(tmp_path / "p", result(resume), resume, "k", "m", Options())
    assert "resume.html" not in plain_names


def test_context_is_plain_data(tailored) -> None:  # type: ignore[no-untyped-def]
    c = context(tailored)
    assert all(isinstance(b, str) for r in c["roles"] for b in r["bullets"])


def test_config_reads_template_keys(tmp_path: Path) -> None:
    cfg = parse_config({"tailor": {"template": "modern", "template_dir": "tpl"}}, tmp_path / "c.yaml")
    assert cfg.template == "modern" and cfg.template_dir == (tmp_path / "tpl").resolve()
    assert parse_config({}, tmp_path / "c.yaml").template == ""


def test_static_page_is_rejected_as_a_template(tmp_path: Path) -> None:
    d = tmp_path / "static"
    d.mkdir()
    (d / "resume.html").write_text("<h1>Someone</h1><ul><li>Fixed text</li></ul>", encoding="utf-8")
    with pytest.raises(TemplateError, match="no .*placeholders"):
        find_template("static", tmp_path)


def test_pretty_dates_and_contact_items(tailored) -> None:  # type: ignore[no-untyped-def]
    from resume_tailor.htmlrender import contact_items, pretty_date, pretty_range

    assert pretty_date("2024-08") == "Aug 2024" and pretty_date("present") == "Present"
    assert pretty_date("2019") == "2019" and pretty_date("2024-13") == "2024-13"
    assert pretty_range("2023-05", "present") == "Mai 2023 – Present".replace("Mai", "May")
    assert pretty_range("", "") == ""
    items = contact_items(tailored)
    assert any(i["href"].startswith("mailto:") for i in items)
    assert all(i["label"] for i in items)
