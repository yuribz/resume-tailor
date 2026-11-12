"""Output rendering. Resume formats are ATS-friendly: one column, plain headings, no tables,
icons, images or text boxes. `match.md` is for you, not for submission, so it may be richer."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from fpdf import FPDF

from .letter import LetterResult
from .models import Analysis, MatchResult
from .pipeline import Result
from .resume_io import Resume
from .tailor import TailoredBullet, TailoredResume


def _contact_line(t: TailoredResume) -> str:
    c = t.contact
    return " | ".join(x for x in (c.location, c.email, c.phone, *c.links) if x)


def _dates(start: str, end: str) -> str:
    return f"{start} - {end}" if start or end else ""


# --- resume.md -------------------------------------------------------------------------------


def resume_markdown(t: TailoredResume) -> str:
    out = [f"# {t.contact.name}", _contact_line(t)]
    if t.summary:
        out += ["", "## Summary", t.summary]
    if t.skills:
        out += ["", "## Skills"] + [f"{g.group}: {', '.join(g.items)}" for g in t.skills]
    out += ["", "## Experience"]
    for r in t.roles:
        e = r.entry
        out += ["", f"### {e.role}, {e.company}"]
        out.append(" | ".join(x for x in (e.location, _dates(e.start, e.end)) if x))
        out += [f"- {b.text}" for b in r.bullets]
    if t.projects:
        out += ["", "## Projects"]
        for p in t.projects:
            out += ["", f"### {p.name}" + (f" ({p.link})" if p.link else "")]
            out += [f"- {b.text}" for b in p.bullets]
    if t.education:
        out += ["", "## Education"]
        for ed in t.education:
            out += ["", f"### {ed.degree}, {ed.school}", _dates(ed.start, ed.end)]
    if t.certifications:
        out += ["", "## Certifications"]
        for c in t.certifications:
            out.append("- " + ", ".join(x for x in (c.name, c.issuer, c.date) if x))
    return "\n".join(line for line in out).replace("\n\n\n", "\n\n").strip() + "\n"


def letter_markdown(letter: LetterResult) -> str:
    return letter.text.strip() + "\n"


# --- match.md --------------------------------------------------------------------------------

_STATUS = {"covered": "Covered", "partial": "Partial", "gap": "Gap", "review": "Your call"}


def match_markdown(r: Result, resume: Resume) -> str:
    p, a, m = r.posting, r.analysis, r.match
    counts = {s: len(m.by_status(s)) for s in ("covered", "partial", "gap", "review")}
    out = [
        f"# Match report: {p.title} at {p.company}",
        "",
        f"Source: {p.source}" + (f" · {p.url}" if p.url else ""),
        f"Seniority read from posting: {a.seniority}",
        "",
        "Covered: {covered} | Partial: {partial} | Gap: {gap} | Your call: {review}".format(
            **counts
        ),
    ]
    if a.deal_breakers:
        out += ["", "## Possible deal-breakers", "Check these before applying."]
        out += [f"- {d}" for d in a.deal_breakers]
    out += ["", "## Requirements"]
    for x in m.matches:
        req = x.requirement
        out += ["", f"### {_STATUS[x.status]}: {req.text}", f"({req.level}) quote: \"{req.quote}\""]
        if req.terms:
            out.append("Terms: " + (" or " if req.alternatives else " and ").join(req.terms))
        for e in x.evidence:
            b = resume.bullet(e.bullet_id)
            out.append(f"- Evidence `{e.bullet_id}` ({e.via}: {e.matched}): {b.text if b else ''}")
        if x.skills:
            out.append("- Listed under skills: " + ", ".join(x.skills))
        out += [f"- Note: {n}" for n in x.notes]
        for s in x.suggestions:
            b = resume.bullet(s.bullet_id)
            out.append(f"- Suggested by the model, not verified, `{s.bullet_id}`: {s.reason}")
            if b:
                out.append(f"  - {b.text}")
    flagged = r.tailored.flagged()
    out += ["", "## Flagged lines"]
    if not flagged:
        out.append("None. Every bullet in the resume is your own wording, or a verified rewrite.")
    for fb in flagged:
        out += _flagged_block(fb)
    if r.letter and r.letter.removed:
        out += ["", "## Cover letter sentences removed"]
        for sentence, findings in r.letter.removed:
            out += [f"- {sentence}"] + [f"  - {f.kind} `{f.claim}`: {f.detail}" for f in findings]
    if r.letter and r.letter.bends:
        out += [
            "", "## Cover letter: skills it names without claiming them",
            "Each of these is framed as something to learn or a bridge from a related skill. "
            "Make sure you are comfortable saying it:",
        ]  # fmt: skip
        out += [f"- **{skill}**: {sentence}" for skill, sentence in r.letter.bends]
    if r.letter and r.letter.stretches:
        out += [
            "", "## Cover letter: sentences worded beyond your bullets",
            "Nothing here breaks a number, tool, title or employer, but the wording goes past "
            "what your bullets say. Keep each only if it is fair:",
        ]  # fmt: skip
        out += [f"- {sentence}" for _, sentence in r.letter.stretches]
    style = [*(f"Cliche: {c}" for c in r.letter.cliches), *r.letter.style] if r.letter else []
    if style:
        out += ["", "## Style", *[f"- {s}" for s in style]]
    if a.dropped:
        out += ["", "## Ignored model claims", "Requirements whose quote is not in the posting:"]
        out += [f"- {d}" for d in a.dropped]
    return "\n".join(out).strip() + "\n"


def _flagged_block(b: TailoredBullet) -> list[str]:
    state = {
        "rejected-rewrite": "rewrite rejected; resume uses your original",
        "accepted": "rewrite accepted by you",
    }.get(b.status, b.status)
    out = [
        "", f"### `{b.bullet_id}` ({state})", f"- Original: {b.original}",
        f"- Rewrite: {b.proposal}",
    ]  # fmt: skip
    out += [f"- {f.severity}: {f.kind} `{f.claim}`: {f.detail}" for f in b.findings]
    return out


# --- PDF -------------------------------------------------------------------------------------

_ASCII = {
    "‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-",
    "…": "...", " ": " ", "•": "-", "·": "|", "→": "->",
}  # fmt: skip
_UNICODE_FONTS = (
    "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/TTF/DejaVuSans.ttf",
)


def latin1_safe(text: str) -> str:
    """Core PDF fonts are Latin-1: map common punctuation, then drop what still can't encode."""
    for k, v in _ASCII.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


@dataclass(frozen=True)
class Layout:
    """Pure formatting knobs. Shrinking these never changes a word of the resume."""

    font: float = 1.0  # multiplier on every font size
    margin: float = 46.0  # left/right, points
    top: float = 44.0  # top/bottom, points
    gap: float = 1.0  # multiplier on spacing between paragraphs and sections


# Tried in order; the first that fits one page wins. The last step is the floor for legibility
# (body text 8.6 pt): below that we stop and report instead of producing unreadable text.
RESUME_LAYOUTS = (
    Layout(),
    Layout(0.96, 42, 38, 0.8),
    Layout(0.92, 38, 32, 0.6),
    Layout(0.88, 34, 28, 0.4),
    Layout(0.86, 32, 24, 0.25),
)


class _Doc(FPDF):
    def __init__(self, layout: Layout = RESUME_LAYOUTS[0]) -> None:
        super().__init__(format="Letter", unit="pt")
        self.layout = layout
        self.set_margins(layout.margin, layout.top, layout.margin)
        self.set_auto_page_break(True, layout.top)
        self.unicode_font = next((f for f in _UNICODE_FONTS if Path(f).exists()), "")
        if self.unicode_font:
            self.add_font("U", "", self.unicode_font)
            bold = self.unicode_font.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
            self.add_font("U", "B", bold if Path(bold).exists() else self.unicode_font)
        self.add_page()

    def txt(self, s: str) -> str:
        return s if self.unicode_font else latin1_safe(s)

    def face(self, bold: bool, size: float) -> None:
        size *= self.layout.font
        if self.unicode_font:
            self.set_font("U", "B" if bold else "", size)
        else:
            self.set_font("Helvetica", "B" if bold else "", size)

    def para(self, text: str, size: float = 10, bold: bool = False, gap: float = 2) -> None:
        self.face(bold, size)
        self.multi_cell(
            0, size * self.layout.font * 1.28, self.txt(text), new_x="LMARGIN", new_y="NEXT"
        )
        self.ln(gap * self.layout.gap)

    def space(self, pts: float) -> None:
        self.ln(pts * self.layout.gap)


_FIXED_DATE = datetime(2000, 1, 1, tzinfo=timezone.utc)


def _pdf_base(compress: bool, layout: Layout = RESUME_LAYOUTS[0]) -> _Doc:
    pdf = _Doc(layout)
    pdf.set_compression(compress)
    pdf.set_title("")
    # fpdf2 stamps the current time (to the second): that made equal inputs render unequal bytes
    pdf.set_creation_date(_FIXED_DATE)
    return pdf


def _resume_doc(t: TailoredResume, compress: bool, layout: Layout) -> _Doc:
    pdf = _pdf_base(compress, layout)
    pdf.para(t.contact.name, 18, True, 2)
    pdf.para(_contact_line(t), 9.5, gap=8)

    def heading(name: str) -> None:
        pdf.space(3)
        pdf.para(name.upper(), 10.5, True, 1)

    if t.summary:
        heading("Summary")
        pdf.para(t.summary)
    if t.skills:
        heading("Skills")
        for g in t.skills:
            pdf.para(f"{g.group}: {', '.join(g.items)}", gap=1)
    heading("Experience")
    for r in t.roles:
        e = r.entry
        pdf.para(f"{e.role}, {e.company}", 10, True, 0)
        pdf.para(" | ".join(x for x in (e.location, _dates(e.start, e.end)) if x), 9.5, gap=2)
        for b in r.bullets:
            pdf.para(f"- {b.text}", gap=1)
        pdf.space(3)
    if t.projects:
        heading("Projects")
        for p in t.projects:
            pdf.para(p.name + (f" ({p.link})" if p.link else ""), 10, True, 0)
            for b in p.bullets:
                pdf.para(f"- {b.text}", gap=1)
    if t.education:
        heading("Education")
        for ed in t.education:
            pdf.para(f"{ed.degree}, {ed.school}  {_dates(ed.start, ed.end)}".strip(), gap=1)
    if t.certifications:
        heading("Certifications")
        for c in t.certifications:
            pdf.para(", ".join(x for x in (c.name, c.issuer, c.date) if x), gap=1)
    return pdf


def resume_pdf_fitted(t: TailoredResume, compress: bool = True) -> tuple[bytes, int]:
    """Render at the roomiest layout that fits one page. Returns (pdf, pages).

    Only font size, margins and spacing change; content is never cut. pages > 1 means even the
    tightest layout overflowed, and the caller should say so."""
    pdf = _resume_doc(t, compress, RESUME_LAYOUTS[0])
    for layout in RESUME_LAYOUTS:
        pdf = _resume_doc(t, compress, layout)
        if pdf.page_no() == 1:
            break
    return bytes(pdf.output()), pdf.page_no()


def resume_pdf(t: TailoredResume, compress: bool = True) -> bytes:
    """Single column, selectable text, standard fonts: parses cleanly in applicant systems."""
    return resume_pdf_fitted(t, compress)[0]


def letter_pdf(letter: LetterResult, compress: bool = True) -> bytes:
    pdf = _pdf_base(compress)
    for para in letter.text.strip().split("\n\n"):
        pdf.para(para, 11, gap=8)
    return bytes(pdf.output())


def requirements_summary(a: Analysis, m: MatchResult) -> str:
    return f"{len(a.requirements)} requirements: " + ", ".join(
        f"{len(m.by_status(s))} {s}" for s in ("covered", "partial", "gap", "review")
    )
