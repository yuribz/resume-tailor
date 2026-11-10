"""Step 4: deterministic verification of generated lines against the master resume.

Pure functions only. No model is ever asked whether a line is true: the model's output is just
data being checked. Every claim in a line must be grounded in that line's ONE source bullet
(plus the bullet's own tags); anything else is a finding. Findings with severity "block" exclude
the line; the caller decides what to do (fail closed).

Claim types: numbers+units, technologies, proper nouns, employers, ownership verbs (two ladders:
never upgraded), scope inflators, seniority titles, years, direction words. A novelty ratio is the
safety net for invented prose that avoids every typed claim.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

from .resume_io import Bullet, Resume
from .terms import BUILTIN_SAME, AliasIndex, build_index, contains, norm, stem

BLOCK = "block"
NOTE = "note"
NOVELTY_LIMIT = 0.35


@dataclass(frozen=True)
class Finding:
    kind: str  # number | tech | posting-only | entity | employer | verb | scope | title | year |
    #            direction | novelty | empty
    severity: str
    claim: str
    detail: str


@dataclass(frozen=True)
class Verdict:
    findings: tuple[Finding, ...] = ()
    novelty: float = 0.0

    @property
    def blocks(self) -> list[Finding]:
        return [f for f in self.findings if f.severity == BLOCK]

    @property
    def ok(self) -> bool:
        return not self.blocks


# --- context ----------------------------------------------------------------------------------


@dataclass(frozen=True)
class Owner:
    """The résumé entry a bullet belongs to: what it may legitimately say about itself."""

    company: str  # employer / school / project name
    role: str
    years: frozenset[int]


@dataclass(frozen=True)
class Context:
    resume: Resume
    index: AliasIndex
    tech: tuple[str, ...]  # technology names worth detecting
    posting_terms: frozenset[str]  # norm'd skill terms the posting asked for
    owners: dict[str, Owner] = field(default_factory=dict)
    organizations: tuple[str, ...] = ()  # every employer and school in the resume


def _years(start: str, end: str) -> frozenset[int]:
    if not start:
        return frozenset()
    y0 = int(start[:4])
    y1 = 3000 if end == "present" else int(end[:4] or y0)
    return frozenset(range(y0, max(y0, y1) + 1))


def build_context(resume: Resume, posting_terms: Iterable[str] = ()) -> Context:
    index = build_index((a.kind, a.terms) for a in resume.aliases)
    names: dict[str, str] = {}

    def add(term: str) -> None:
        if len(term.strip()) >= 2:
            names.setdefault(norm(term), term.strip())

    for g in resume.skills:
        for item in g.items:
            for f in index.same_forms(item):
                add(f)
    for a in resume.aliases:
        if a.kind == "same":
            for t in a.terms:
                add(t)
    for group in BUILTIN_SAME:
        for t in group:
            add(t)
    posting = frozenset(norm(t) for t in posting_terms)
    for t in posting_terms:
        add(t)

    owners: dict[str, Owner] = {}
    for e in resume.experience:
        for b in e.bullets:
            owners[b.id] = Owner(e.company, e.role, _years(e.start, e.end))
    for p in resume.projects:
        for b in p.bullets:
            owners[b.id] = Owner(p.name, "", frozenset())
    for ed in resume.education:
        for b in ed.details:
            owners[b.id] = Owner(ed.school, ed.degree, _years(ed.start, ed.end or ed.start))
    orgs = tuple(
        dict.fromkeys([e.company for e in resume.experience] + [e.school for e in resume.education])
    )
    return Context(resume, index, tuple(names.values()), posting, owners, orgs)


# --- text helpers -----------------------------------------------------------------------------

_STOP = frozenset(
    """the and for with that this you your our are was were been being will have has had from into
    over using used use also than then each other their them they its via per such more most all
    any can may not but out off who whom which what when where while within across through about
    both between under after before during onto upon""".split()
)


def _ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z][a-z0-9+#'-]*", text.lower())


def _content_tokens(text: str) -> set[str]:
    return {stem(w) for w in _words(text) if w not in _STOP and len(w) >= 3}


# --- numbers ----------------------------------------------------------------------------------

_MULT = {"k": 1e3, "thousand": 1e3, "m": 1e6, "million": 1e6, "b": 1e9, "billion": 1e9}
_WORD_NUMS = {
    "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "fifteen": 15, "twenty": 20, "thirty": 30,
    "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}  # fmt: skip
_UNIT_SKIP = frozenset(
    "of to and in from the for on with by at as a an or per is are was were be that which".split()
)
_NUM_RE = re.compile(
    r"(?<![\w.])(\$?)(\d{1,3}(?:,\d{3})+|\d+)(\.\d+)?"
    r"(?:\s?(%|\+|k\b|m\b|b\b|million\b|billion\b|thousand\b|x\b))?(?:\s+([A-Za-z][A-Za-z-]*))?(?:\s+([A-Za-z][A-Za-z-]*))?",
    re.I,
)
_WORD_NUM_RE = re.compile(
    r"\b(" + "|".join(_WORD_NUMS) + r")\b(?:\s+([A-Za-z][A-Za-z-]*))?(?:\s+([A-Za-z][A-Za-z-]*))?",
    re.I,
)
Num = tuple[float, frozenset[str]]  # value, acceptable unit words (empty = unit unknown)


def _unit(word: str | None) -> str:
    if not word or word.lower() in _UNIT_SKIP:
        return ""
    return stem(word)


def number_claims(text: str) -> list[tuple[Num, str]]:
    """(value, unit) pairs with the raw text they came from. Years like 2021 are not numbers."""
    out: list[tuple[Num, str]] = []
    for m in _NUM_RE.finditer(text):
        dollar, whole, frac, suffix, nxt, nxt2 = m.groups()
        value = float(whole.replace(",", "") + (frac or ""))
        if not suffix and not dollar and not frac and 1950 <= value <= 2100 and len(whole) == 4:
            continue
        suffix = suffix or ""
        units: set[str] = set()
        if suffix == "%":
            units = {"%"}
        elif suffix.lower() == "x":
            units = {"x"}
        else:
            value *= _MULT.get(suffix.lower(), 1)
            first = _unit(nxt)
            units = {first} if first else set()
            if first:  # "40 support staff": either word names the unit
                units |= {u for u in (_unit(nxt2),) if u}
        if dollar:
            units = {"$"}
        out.append(((value, frozenset(units)), m.group(0).strip()))
    for m in _WORD_NUM_RE.finditer(text):
        first = _unit(m.group(2))
        second = _unit(m.group(3))
        units = {u for u in (first, second if first else "") if u}
        out.append(((float(_WORD_NUMS[m.group(1).lower()]), frozenset(units)), m.group(0).strip()))
    return out


def _num_grounded(claim: Num, source: Sequence[Num]) -> bool:
    return any(
        abs(claim[0] - v) < 1e-9 and (not claim[1] or not u or bool(claim[1] & u))
        for v, u in source
    )


def _check_numbers(text: str, source_text: str) -> list[Finding]:
    src = [c for c, _ in number_claims(source_text)]
    return [
        Finding("number", BLOCK, raw, "number/unit not in the source bullet")
        for claim, raw in number_claims(text)
        if not _num_grounded(claim, src)
    ]


# --- ownership verbs --------------------------------------------------------------------------

_TECH_LADDER: dict[int, str] = {
    1: "assist assisted assisting assists help helped helping helps support supported supporting "
    "supports contribute contributed contributing contributes participate participated "
    "participating",
    2: "maintain maintained maintaining maintains build built building builds develop developed "
    "developing develops implement implemented implementing implements write wrote writing "
    "writes create created creating creates deliver delivered delivering delivers ship shipped "
    "shipping ships deploy deployed deploying deploys automate automated automating automates "
    "migrate migrated migrating migrates optimize optimized optimizing optimizes refactor "
    "refactored refactoring integrate integrated integrating configure configured configuring",
    3: "design designed designing designs architect architected architecting architects own owned "
    "owning owns spearhead spearheaded spearheading pioneer pioneered pioneering establish "
    "established establishing drive drove driven driving define defined defining",
}
_PEOPLE_LADDER: dict[int, str] = {
    1: "mentor mentored mentoring mentors coach coached coaching train trained training trains "
    "onboard onboarded onboarding",
    2: "lead led leading leads supervise supervised supervising supervises",
    3: "manage managed managing manages oversee oversaw overseeing oversees",
}


def _ladder_map(ladder: dict[int, str]) -> dict[str, int]:
    return {w: lvl for lvl, words in ladder.items() for w in words.split()}


_LADDERS = {"technical": _ladder_map(_TECH_LADDER), "people": _ladder_map(_PEOPLE_LADDER)}


def _ladder_level(text: str, ladder: dict[str, int]) -> tuple[int, str]:
    best, word = 0, ""
    for w in _words(text):
        lvl = ladder.get(w, 0)
        if lvl > best:
            best, word = lvl, w
    return best, word


def _check_verbs(text: str, source_text: str) -> list[Finding]:
    out: list[Finding] = []
    for name, ladder in _LADDERS.items():
        o_lvl, o_word = _ladder_level(text, ladder)
        s_lvl, s_word = _ladder_level(source_text, ladder)
        if o_lvl <= s_lvl:
            continue
        if s_lvl == 0 and name == "technical" and o_lvl == 2:
            out.append(Finding("verb", NOTE, o_word, "verb not in the source bullet (check it)"))
        else:
            was = f"'{s_word}'" if s_word else "no such verb"
            out.append(
                Finding("verb", BLOCK, o_word, f"{name} ownership upgraded: source has {was}")
            )
    return out


# --- scope, titles, direction -----------------------------------------------------------------

_SCOPE = frozenset(
    """sole solely single-handedly entire company-wide organization-wide enterprise-wide enterprise
    global worldwide all every dozens hundreds thousands millions billions countless numerous
    massive flagship""".split()
)
_TITLES = frozenset(
    """senior principal staff director manager architect vp chief founder founding head executive
    cto ceo""".split()
)
_INCREASE = frozenset("increased grew raised expanded doubled tripled".split())
_DECREASE = frozenset("reduced cut decreased lowered shrank slashed minimized halved".split())


def _check_scope_titles(text: str, source_text: str, role: str) -> list[Finding]:
    src = set(_words(source_text)) | set(_words(role))
    out: list[Finding] = []
    for w in dict.fromkeys(_words(text)):
        if w in _SCOPE and w not in src:
            out.append(Finding("scope", BLOCK, w, "scope word not in the source bullet"))
        elif w in _TITLES and w not in src:
            out.append(Finding("title", BLOCK, w, "title/seniority word not in source or role"))
    return out


def _check_direction(text: str, source_text: str) -> list[Finding]:
    o, s = set(_words(text)), set(_words(source_text))
    out: list[Finding] = []
    if o & _INCREASE and s & _DECREASE and not s & _INCREASE:
        out.append(Finding("direction", BLOCK, ", ".join(sorted(o & _INCREASE)),
                           "source says the opposite direction"))  # fmt: skip
    if o & _DECREASE and s & _INCREASE and not s & _DECREASE:
        out.append(Finding("direction", BLOCK, ", ".join(sorted(o & _DECREASE)),
                           "source says the opposite direction"))  # fmt: skip
    return out


# --- technologies, entities, employers, years -------------------------------------------------


def _check_tech(
    text: str, source_text: str, source_tags: str, ctx: Context
) -> tuple[list[Finding], set[str]]:
    grounding = f"{source_text} {source_tags}"
    out: list[Finding] = []
    seen: set[str] = set()
    for term in ctx.tech:
        if not contains(text, term):
            continue
        forms = ctx.index.same_forms(term)
        key = norm(forms[0]) if forms else norm(term)
        if key in seen:
            continue
        seen.add(key)
        if any(contains(grounding, f) for f in forms):
            continue
        posting_only = any(norm(f) in ctx.posting_terms for f in forms)
        elsewhere = _resume_mentions(ctx, forms)
        if posting_only and not elsewhere:
            out.append(Finding("posting-only", BLOCK, term,
                               "skill is only in the job posting, not your resume"))  # fmt: skip
        elif elsewhere:
            out.append(Finding("tech", BLOCK, term,
                               "technology belongs to a different bullet or section"))  # fmt: skip
        else:
            out.append(Finding("tech", BLOCK, term, "technology not in the source bullet"))
    return out, seen


def _resume_mentions(ctx: Context, forms: list[str]) -> bool:
    r = ctx.resume
    blobs = [i for g in r.skills for i in g.items] + [b.text for b in r.all_bullets()]
    return any(contains(blob, f) for blob in blobs for f in forms)


_PUNCT = ".,;:!?()[]{}\"'"


def _proper_nouns(text: str) -> list[str]:
    """Capitalised mid-sentence words, CamelCase, ACRONYMS and symbol-bearing names."""
    out: list[str] = []
    tokens = text.split()
    for i, raw in enumerate(tokens):
        tok = raw.strip(_PUNCT)
        tok = re.sub(r"['\u2019]s$", "", tok)  # possessive: GitLab's -> GitLab
        if len(tok) < 2 or not tok[0].isalpha() and tok[0] not in ".":
            continue
        sentence_start = i == 0 or tokens[i - 1][-1:] in ".!?"
        camel = bool(re.search(r"[a-z][A-Z]", tok))
        acronym = tok.isupper() and len(tok) >= 2 and tok.isalpha()
        symbol = any(c in tok for c in "+#") or (any(c.isdigit() for c in tok) and tok[0].isupper())
        capital = tok[0].isupper() and not sentence_start
        if camel or acronym or symbol or capital:
            out.append(tok)
    return out


def _check_entities(
    text: str,
    source_text: str,
    source_tags: str,
    allowed: Iterable[str],
    ctx: Context,
    done: set[str],
) -> list[Finding]:
    # organisation names are judged by the employer check, not here
    ground = set(_words(f"{source_text} {source_tags}")) | {
        w for name in [*allowed, *ctx.organizations] for w in _words(name)
    }
    out: list[Finding] = []
    for tok in dict.fromkeys(_proper_nouns(text)):
        low = tok.lower()
        if low in ground:
            continue
        # already judged as a technology above
        if any(norm(tok) == d or norm(tok) in {norm(f) for f in ctx.index.same_forms(d)}
               for d in done):  # fmt: skip
            continue
        if low.rstrip("s") in ground or low in {w.rstrip("s") for w in ground}:
            continue
        out.append(Finding("entity", BLOCK, tok, "name not in the source bullet"))
    return out


def _check_employers(text: str, allowed_orgs: set[str], ctx: Context) -> list[Finding]:
    """Naming an employer/school that does not own the source material is a misattribution."""
    return [
        Finding("employer", BLOCK, org, "names an employer/school this material doesn't belong to")
        for org in ctx.organizations
        if norm(org) not in allowed_orgs and contains(text, org)
    ]


_YEAR_RE = re.compile(r"\b(19[5-9]\d|20\d\d)\b")


def _check_years(text: str, source_text: str, owner: Owner | None) -> list[Finding]:
    ok = {int(y) for y in _YEAR_RE.findall(source_text)} | (set(owner.years) if owner else set())
    return [
        Finding("year", BLOCK, y, "year not in the source bullet or its role's dates")
        for y in dict.fromkeys(_YEAR_RE.findall(text))
        if int(y) not in ok
    ]


# --- novelty ----------------------------------------------------------------------------------


def novelty(text: str, source_text: str, source_tags: str = "") -> tuple[float, list[str]]:
    out = _content_tokens(text)
    if not out:
        return 0.0, []
    novel = sorted(out - _content_tokens(f"{source_text} {source_tags}"))
    return len(novel) / len(out), novel


# --- public API -------------------------------------------------------------------------------


def verify_line(text: str, source: Bullet, ctx: Context) -> Verdict:
    """Check one generated bullet against the single bullet it claims to come from."""
    if not _ws(text):
        return Verdict((Finding("empty", BLOCK, "", "empty line"),))
    if _ws(text) == _ws(source.text):
        return Verdict()  # verbatim: nothing to check
    owner = ctx.owners.get(source.id)
    tags = " ".join(source.tags)
    findings: list[Finding] = []
    findings += _check_numbers(text, source.text)
    tech, done = _check_tech(text, source.text, tags, ctx)
    findings += tech
    allowed = [owner.company, owner.role] if owner else []
    findings += _check_entities(text, source.text, tags, allowed, ctx, done)
    findings += _check_employers(text, {norm(owner.company)} if owner else set(), ctx)
    findings += _check_verbs(text, source.text)
    findings += _check_scope_titles(text, source.text, owner.role if owner else "")
    findings += _check_direction(text, source.text)
    findings += _check_years(text, source.text, owner)
    ratio, novel = novelty(text, source.text, tags)
    if ratio > NOVELTY_LIMIT:
        findings.append(
            Finding("novelty", BLOCK, ", ".join(novel[:6]),
                    f"{ratio:.0%} of the content words are not in the source bullet")  # fmt: skip
        )
    return Verdict(tuple(findings), ratio)


_NOT_A_STOP = {"mr", "mrs", "ms", "dr", "vs", "etc", "e.g", "i.e", "inc", "co", "sr", "jr"}


def split_sentences(text: str) -> list[str]:
    """Split on sentence punctuation + capital, but not after "U.S.", "e.g." and the like."""
    out: list[str] = []
    start = 0
    for m in re.finditer(r"[.!?]+\s+(?=[A-Z\"'])|\n+", text):
        before = text[start : m.start()].split()
        last = before[-1].lower().rstrip(".") if before else ""
        if m.group().strip() and (
            last in _NOT_A_STOP or re.fullmatch(r"(?:[a-z]\.)+[a-z]", last, re.I)
        ):
            continue
        out.append(text[start : m.start() + len(m.group().rstrip())].strip())
        start = m.end()
    out.append(text[start:].strip())
    return [p for p in out if p]


LETTER_NOVELTY_LIMIT = NOVELTY_LIMIT  # a letter is held to the same bar as a resume line
_EXPERIENCE_CLAIM = re.compile(
    r"\b(my (experience|background|work|expertise|skills?|track)|i (have|had|ve|did|do)\b|"
    r"i've|experience (in|with|of)|skilled|expert|i (built|led|wrote|designed|developed|"
    r"maintained|managed|ran|created|shipped|delivered|migrated|implemented|worked|used|owned|"
    r"cut|reduced|improved|automated|deployed))",
    re.I,
)


def _check_letter_claims(sentence: str, support_text: str, names: Iterable[str]) -> list[Finding]:
    """Sentences that claim experience must stay close to the bullets they draw on."""
    if not _EXPERIENCE_CLAIM.search(sentence):
        return []
    skip = {w for n in names for w in _words(n)}
    toks = {t for t in _content_tokens(sentence) if t not in {stem(w) for w in skip}}
    if not toks:
        return []
    novel = toks - _content_tokens(support_text)
    ratio = len(novel) / len(toks)
    if ratio > LETTER_NOVELTY_LIMIT:
        detail = f"experience claim not supported by your bullets ({ratio:.0%} new words)"
        return [Finding("novelty", BLOCK, ", ".join(sorted(novel)[:6]), detail)]
    return []


def _supporting(sentence: str, bullets: Sequence[Bullet]) -> list[Bullet]:
    """The bullets a sentence demonstrably draws on: >=2 shared content words, else the best one."""
    toks = _content_tokens(sentence)
    scored = sorted(((len(toks & _content_tokens(b.text)), b) for b in bullets),
                    key=lambda x: -x[0])  # fmt: skip
    strong = [b for n, b in scored if n >= 2]
    return strong or ([scored[0][1]] if scored and scored[0][0] >= 1 else [])


def verify_letter(
    text: str,
    bullets: Sequence[Bullet],
    ctx: Context,
    allowed_names: Iterable[str] = (),
) -> list[tuple[str, Verdict]]:
    """Check each letter sentence against the verified bullets it draws on.

    Numbers, technologies, names, years and ownership verbs must be grounded in those bullets
    (not in the whole pool, which would let facts from different jobs be fused), and an employer
    may only be named if it owns one of them."""
    names = list(allowed_names)
    pool_orgs = {norm(ctx.owners[b.id].company) for b in bullets if b.id in ctx.owners}
    results: list[tuple[str, Verdict]] = []
    for sentence in split_sentences(text):
        support = _supporting(sentence, bullets)
        src = " ".join(b.text for b in support)
        tags = " ".join(t for b in support for t in b.tags)
        orgs = {norm(ctx.owners[b.id].company) for b in support if b.id in ctx.owners}
        findings: list[Finding] = []
        findings += _check_numbers(sentence, src)
        tech, done = _check_tech(sentence, src, tags, ctx)
        findings += tech
        findings += _check_entities(sentence, src, tags, names, ctx, done)
        findings += _check_employers(sentence, orgs if support else pool_orgs, ctx)
        findings += _check_verbs(sentence, src)
        findings += _check_scope_titles(sentence, src, " ".join(names))
        findings += _check_direction(sentence, src)
        findings += _check_years(sentence, src, None)
        findings += _check_letter_claims(sentence, src, names)
        results.append((sentence, Verdict(tuple(findings))))
    return results
