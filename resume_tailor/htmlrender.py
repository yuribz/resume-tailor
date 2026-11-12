"""HTML/CSS resume templates (optional extra: `pip install -e '.[html]'`).

A template is a folder with `resume.html` (Jinja2) and `style.css`. It receives only text that
already passed the verifier, as plain data, so a template can style and arrange the resume but
cannot add a claim to it. The HTML is rendered to PDF locally by WeasyPrint (no browser)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

from .render import RESUME_LAYOUTS, Layout, _contact_line, _dates
from .tailor import TailoredResume

BUILTIN_DIR = Path(__file__).parent / "templates"
HTML_FILE = "resume.html"
CSS_FILE = "style.css"


class TemplateError(ValueError):
    pass


def find_template(name: str, user_dir: Path) -> Path:
    """A path to a folder, a folder under `user_dir`, or a built-in template name."""
    candidates = [Path(name).expanduser(), user_dir / name, BUILTIN_DIR / name]
    for c in candidates:
        if (c / HTML_FILE).is_file():
            _check_has_placeholders(c / HTML_FILE)
            return c.resolve()
    raise TemplateError(
        f"template {name!r} not found: looked for {HTML_FILE} in "
        + ", ".join(str(c) for c in candidates)
    )


def _check_has_placeholders(path: Path) -> None:
    """A page with no Jinja placeholders is a finished document, not a template: rendering it
    would print that fixed text instead of the tailored resume."""
    text = path.read_text(encoding="utf-8")
    if "{{" not in text and "{%" not in text:
        raise TemplateError(
            f"{path} has no {{{{ placeholders }}}} or {{% loops %}}, so it would print its own "
            "fixed text instead of the tailored resume. Turn it into a template (see README)."
        )


def fingerprint(tpl: Path) -> str:
    """Name + content hash, so editing a template invalidates saved outputs."""
    h = hashlib.sha256()
    for f in (HTML_FILE, CSS_FILE):
        p = tpl / f
        h.update(p.read_bytes() if p.is_file() else b"")
    return f"{tpl.name}:{h.hexdigest()[:16]}"


_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")


def pretty_date(value: str) -> str:
    """'2024-08' -> 'Aug 2024', 'present' -> 'Present'; anything else is shown as written."""
    m = re.fullmatch(r"(\d{4})-(\d{2})", value.strip())
    if m and 1 <= int(m.group(2)) <= 12:
        return f"{_MONTHS[int(m.group(2)) - 1]} {m.group(1)}"
    return "Present" if value.strip().lower() == "present" else value


def pretty_range(start: str, end: str) -> str:
    return f"{pretty_date(start)} \u2013 {pretty_date(end)}" if start or end else ""


def _link(url: str) -> dict[str, str]:
    href = url if re.match(r"[a-z]+:", url) else f"https://{url}"
    return {"label": re.sub(r"^https?://(www\.)?", "", url).rstrip("/"), "href": href}


def contact_items(t: TailoredResume) -> list[dict[str, str]]:
    """Contact details in resume order, each with a label and (when linkable) an href."""
    c = t.contact
    items = [{"label": c.location, "href": ""}, {"label": c.phone, "href": ""}]
    if c.email:
        items.append({"label": c.email, "href": f"mailto:{c.email}"})
    items += [_link(u) for u in c.links]
    return [i for i in items if i["label"]]


def context(t: TailoredResume) -> dict[str, Any]:
    """Plain data for templates. Bullets are strings; every string is already verified."""
    c = t.contact
    return {
        "name": c.name,
        "contact": {"location": c.location, "email": c.email, "phone": c.phone,
                    "links": list(c.links)},
        "contact_line": _contact_line(t),
        "contact_items": contact_items(t),
        "summary": t.summary,
        "skills": [{"group": g.group, "items": list(g.items)} for g in t.skills],
        "roles": [
            {"role": r.entry.role, "company": r.entry.company, "location": r.entry.location,
             "start": r.entry.start, "end": r.entry.end,
             "dates": _dates(r.entry.start, r.entry.end),
             "dates_long": pretty_range(r.entry.start, r.entry.end),
             "bullets": [b.text for b in r.bullets]}
            for r in t.roles
        ],
        "projects": [
            {"name": p.name, "link": p.link, "bullets": [b.text for b in p.bullets]}
            for p in t.projects
        ],
        "education": [
            {"school": e.school, "degree": e.degree, "start": e.start, "end": e.end,
             "dates": _dates(e.start, e.end), "dates_long": pretty_range(e.start, e.end),
             "details": [d.text for d in e.details]}
            for e in t.education
        ],
        "certifications": [
            {"name": x.name, "issuer": x.issuer, "date": x.date,
             "line": ", ".join(p for p in (x.name, x.issuer, x.date) if p)}
            for x in t.certifications
        ],
    }  # fmt: skip


def _prelude(layout: Layout) -> str:
    """Layout knobs as CSS variables, plus the page box. Templates scale with var(--scale)."""
    return (
        f":root{{--scale:{layout.font};--gap:{layout.gap};"
        f"--margin:{layout.margin}pt;--top:{layout.top}pt}}\n"
        f"@page{{size:Letter;margin:{layout.top}pt {layout.margin}pt}}\n"
    )


def render_html(t: TailoredResume, tpl: Path, layout: Layout = RESUME_LAYOUTS[0]) -> str:
    try:
        from jinja2 import FileSystemLoader, StrictUndefined
        from jinja2 import TemplateError as JinjaError
        from jinja2.sandbox import SandboxedEnvironment
        from markupsafe import Markup
    except ImportError as e:
        raise TemplateError("HTML templates need jinja2: pip install -e '.[html]'") from e
    env = SandboxedEnvironment(
        loader=FileSystemLoader(str(tpl)), autoescape=True, undefined=StrictUndefined
    )
    css_path = tpl / CSS_FILE
    css = css_path.read_text(encoding="utf-8") if css_path.is_file() else ""
    try:
        return env.get_template(HTML_FILE).render(
            **context(t), css=Markup(_prelude(layout) + css)
        )
    except JinjaError as e:
        raise TemplateError(f"{tpl / HTML_FILE}: {e}") from e


def html_to_pdf(html: str, base_url: Path) -> tuple[bytes, int]:
    try:
        from weasyprint import HTML
    except ImportError as e:
        raise TemplateError("HTML to PDF needs weasyprint: pip install -e '.[html]'") from e
    doc = HTML(string=html, base_url=str(base_url)).render()
    return bytes(doc.write_pdf() or b""), len(doc.pages)


def render_fitted(t: TailoredResume, tpl: Path) -> tuple[str, bytes, int]:
    """(html, pdf, pages) from the roomiest layout that fits one page.

    Only the template's CSS variables change, never the content. A template that ignores
    --scale/--gap/--margin simply cannot shrink, and pages > 1 is reported to the caller."""
    html, pdf, pages = "", b"", 0
    for layout in RESUME_LAYOUTS:
        html = render_html(t, tpl, layout)
        pdf, pages = html_to_pdf(html, tpl)
        if pages == 1:
            break
    return html, pdf, pages
