"""Output rendering. Resume formats are ATS-friendly: one column, plain headings, no tables,
icons, images or text boxes. `match.md` is for you, not for submission, so it may be richer."""

from __future__ import annotations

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
    if r.letter and r.letter.cliches:
        out += ["", "## Style", "Cliches still in the letter: " + ", ".join(r.letter.cliches)]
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


class _Doc(FPDF):
    def __init__(self) -> None:
        super().__init__(format="Letter", unit="pt")
        self.set_margins(54, 54, 54)
        self.set_auto_page_break(True, 54)
        self.unicode_font = next((f for f in _UNICODE_FONTS if Path(f).exists()), "")
        if self.unicode_font:
            self.add_font("U", "", self.unicode_font)
            bold = self.unicode_font.replace("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")
            self.add_font("U", "B", bold if Path(bold).exists() else self.unicode_font)
        self.add_page()

    def txt(self, s: str) -> str:
        return s if self.unicode_font else latin1_safe(s)

    def face(self, bold: bool, size: float) -> None:
        if self.unicode_font:
            self.set_font("U", "B" if bold else "", size)
        else:
            self.set_font("Helvetica", "B" if bold else "", size)

    def para(self, text: str, size: float = 10.5, bold: bool = False, gap: float = 3) -> None:
        self.face(bold, size)
        self.multi_cell(0, size * 1.35, self.txt(text), new_x="LMARGIN", new_y="NEXT")
        self.ln(gap)


def _pdf_base(compress: bool) -> _Doc:
    pdf = _Doc()
    pdf.set_compression(compress)
    pdf.set_title("")
    return pdf


def resume_pdf(t: TailoredResume, compress: bool = True) -> bytes:
    """Single column, selectable text, standard fonts: parses cleanly in applicant systems."""
    pdf = _pdf_base(compress)
    pdf.para(t.contact.name, 18, True, 2)
    pdf.para(_contact_line(t), 9.5, gap=8)

    def heading(name: str) -> None:
        pdf.ln(4)
        pdf.para(name.upper(), 11, True, 2)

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
        pdf.para(f"{e.role}, {e.company}", 10.5, True, 0)
        pdf.para(" | ".join(x for x in (e.location, _dates(e.start, e.end)) if x), 9.5, gap=2)
        for b in r.bullets:
            pdf.para(f"- {b.text}", gap=1)
        pdf.ln(4)
    if t.projects:
        heading("Projects")
        for p in t.projects:
            pdf.para(p.name + (f" ({p.link})" if p.link else ""), 10.5, True, 0)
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
    return bytes(pdf.output())


def letter_pdf(letter: LetterResult, compress: bool = True) -> bytes:
    pdf = _pdf_base(compress)
    for para in letter.text.strip().split("\n\n"):
        pdf.para(para, 11, gap=8)
    return bytes(pdf.output())


def requirements_summary(a: Analysis, m: MatchResult) -> str:
    return f"{len(a.requirements)} requirements: " + ", ".join(
        f"{len(m.by_status(s))} {s}" for s in ("covered", "partial", "gap", "review")
    )
