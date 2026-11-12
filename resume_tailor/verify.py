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
    both between under after before during onto upon how those these would could should i'd i'm
    i've i'll we're it's here there very just really even still now our ours whose whether
    because since though although until unless""".split()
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


_POSSESSIVE = frozenset("my your their our its his her one's on of".split())


def _ladder_level(text: str, ladder: dict[str, int]) -> tuple[int, str]:
    best, word = 0, ""
    words = _words(text)
    for i, w in enumerate(words):
        if w == "own" and i and words[i - 1] in _POSSESSIVE:
            continue  # "my own work" is an adjective, not "I own it"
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
    text: str, source_text: str, source_tags: str, ctx: Context, relaxed: str = ""
) -> tuple[list[Finding], set[str]]:
    """`relaxed` is "" (strict), "soft" (the clause only expresses willingness or a bridge) or
    "role" (the clause talks about the role, not the candidate). Relaxed clauses may name skills
    from the posting or elsewhere in the resume; a technology in neither stays blocked."""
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
        if relaxed and (posting_only or elsewhere):
            if relaxed == "soft" and posting_only and not elsewhere:
                out.append(Finding("bend", NOTE, term, "named to learn or bridge to"))
            continue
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
        if re.fullmatch(r"I['\u2019](?:m|d|ve|ll)", tok):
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


LETTER_NOVELTY_LIMIT = 0.45  # per experience clause: looser than a resume line (0.35)
STRETCH_FROM = 0.25  # between this and the limit a claim is allowed but flagged for review
TAIL_NOVELTY_LIMIT = 0.25  # "..., ensuring X": an outcome added to a fact must be nearly all fact
_EXPERIENCE_CLAIM = re.compile(
    r"\b(my (experience|background|work|expertise|skills?|track|ability|abilities|capacity|"
    r"strengths?|proficiency|grasp|command)|(?:grasp|command|mastery) of|"
    r"i (have|had|ve|did|do)\b|i can\b|i(?:'m| am) (?:able|capable|good|strong|skilled)|"
    r"i (?:also |now |currently |still |regularly )?(?:ensure|keep|handle|run|work|optimi[sz]e|"
    r"reduce|improve|monitor|debug|own|manage|lead|build|design|develop|maintain|write|deliver|"
    r"ship|deploy|automate|oversee|drive|scale|support|coordinate|create|implement|architect)\b|"
    r"i know how|(?:show|shows|showing|demonstrates?|demonstrating|proves?|proving) (?:that )?i\b|"
    r"i've|experience (in|with|of)|skilled|expert|i (built|led|wrote|designed|developed|"
    r"maintained|managed|ran|created|shipped|delivered|migrated|implemented|worked|used|owned|"
    r"cut|reduced|improved|automated|deployed))",
    re.I,
)
# Anything that asserts the candidate can do / has done something.
_CLAIMY = re.compile(
    _EXPERIENCE_CLAIM.pattern
    + r"|\b(experienced|proficient|fluent|comfortable (?:with|in)|familiar(?:ity)? with|versed|"
    r"hands-on|well[- ]versed|strong (?:in|with)|background in|expertise)\b",
    re.I,
)
# The three kinds of sentence that are allowed to touch skills the resume does not back.
_GAP = re.compile(
    r"\b(haven't|have not|hasn't|not yet|yet to|new to me|never (?:used|worked|touched)|"
    r"no (?:direct |hands-on |professional |prior |formal )?(?:experience|exposure)|"
    r"don't (?:yet )?have (?:any |direct |hands-on )?(?:experience|exposure))\b",
    re.I,
)
_WILL = re.compile(
    r"\b(learn(?:ing)?|pick(?:ing)? up|get up to speed|ramp(?:ing)? up|keen|eager|open to|"
    r"happy to|glad to|interested in|drawn to|curious|appeals?|looking to (?:grow|build|deepen)|"
    r"want(?:s)? to (?:learn|grow|deepen)|look(?:ing)? forward to (?:learn|work)|"
    r"excited (?:about|by|to learn)|(?:draws?|excites?|interests?|attracts?|motivates?|"
    r"intrigues?) me)\b",
    re.I,
)
_BRIDGE = re.compile(
    r"\b(carr(?:y|ies|ied) over|transfer(?:s|red)?|translat\w+|similar|comparable|"
    r"closely related|adjacent|same (?:ideas|concepts|principles|fundamentals))\b",
    re.I,
)
# "expand my skills" states intent; it is not a claim about experience
_GROWING = re.compile(
    r"\b(?:expand|grow|deepen|broaden|sharpen|strengthen|build on|add to|extend)\w*\s+"
    r"(?:my|our)\s+(?:skills?|experience|background|knowledge|expertise)\b"
    r"|\bi (?:can|could|would|will|'d|'ll) (?:contribute|help|support|bring|add|offer|be)\b",
    re.I,
)
# reflection on a fact ("..., giving me insight into X") is allowed but flagged for review
_REFLECT = re.compile(
    r"^\W*(?:giving|teaching|gaining|showing|"
    r"which\s+(?:taught|showed|gave|required|meant|helped))\b",
    re.I,
)
# a participial tail adds an outcome to the fact before it
_TAIL = re.compile(
    r"^\W*(?:ensuring|allowing|enabling|helping|making|resulting in|leading to|so that|"
    r"which (?:ensured|allowed|enabled|helped|made|resulted|led))\b",
    re.I,
)
_FIRST = re.compile(r"\b(i|i've|i'm|i'd|i'll|my|me|myself|mine)\b", re.I)
_DONE = re.compile(
    r"\b(used|built|worked|deployed|managed|ran|wrote|shipped|developed|operated|configured|"
    r"maintained|implemented|designed|led|owned|migrated|automated)\b",
    re.I,
)
_HAVE_SKILL = (
    r"(?:experience|expertise|experienced|proficient|fluent|comfortable|familiar|skilled|expert)"
    r"\s+(?:with|in|of|using)"
)
# "... meets your need for X": what follows describes the role's needs, not the candidate
_FITS = (
    r"(?:meets?|matches|fits|aligns? with|mirrors?|reflects?|echoes|parallels?|"
    r"maps? (?:directly )?(?:to|onto)|addresses|speaks to|lines up with|is relevant to)"
    r"\s+(?:your|the|this|these|\w+['\u2019]s)\b"
)
_CLAUSE_SPLIT = re.compile(
    r"\s*(?:;|—|–|\s-\s"
    r"|,\s+(?=(?:but|while|so|though|although|yet|whereas|which)\b)"
    r"|,\s+(?=and\s+(?:I|my|the|this|that|it|these|those)\b)"
    r"|,\s+(?=(?:I|my)\b)"
    r"|\s+(?=(?:but|although|though|whereas)\b)"
    r"|\s+(?=and I\b)"
    r"|\s+(?:(?:also|directly|that|which)\s+)?(?=" + _FITS + r")"
    r"|\s+(?=(?:feels?|seems?|sounds?|looks?)\s+(?:\w+\s+){0,2}?"
    r"(?:aligned|relevant|similar|close|connected|related|familiar)\b)"
    r"|,\s+(?=(?:ensuring|allowing|enabling|helping|making|resulting in|leading to)\b)"
    r"|,\s+(?=(?:giving|teaching|gaining|which (?:taught|showed|gave)) )"
    r"|[,.]?\s+(?=(?:shows?|showing|demonstrates?|demonstrating|proves?|proving)\s+(?:that\s+)?(?:I|my)\b)"
    r")\s*"
)


def split_clauses(sentence: str) -> list[str]:
    return [c for c in _CLAUSE_SPLIT.split(sentence) if c and c.strip()]


_OUTCOME = frozenset(
    """promoted promotion promotions award awarded awards recognized recognised recognition
    praised honored honoured rewarded bonus raise saved revenue profit profits""".split()
)


def _check_outcomes(text: str, source_text: str) -> list[Finding]:
    """Reflection is welcome; invented honours and business results are not."""
    src = set(_words(source_text))
    return [
        Finding("outcome", BLOCK, w, "result or recognition not in the source bullet")
        for w in dict.fromkeys(_words(text))
        if w in _OUTCOME and w not in src
    ]


def _check_tail(clause: str, support_text: str, names: Iterable[str]) -> list[Finding]:
    skip = {stem(w) for n in names for w in _words(n)}
    toks = {t for t in _content_tokens(clause) if t not in skip}
    if not toks:
        return []
    novel = toks - _content_tokens(support_text)
    if len(novel) / len(toks) > TAIL_NOVELTY_LIMIT:
        return [Finding("novelty", BLOCK, ", ".join(sorted(novel)[:6]),
                        "outcome added to the fact is not in your bullets")]  # fmt: skip
    return []


# words too generic to identify an invented capability: they frame a claim rather than add to it
_FRAMING = frozenset(
    stem(w) for w in """experience experienced skill skills work background expertise knowledge
    foundation insight give gives giving bring brings strong solid real hands-on
    welcome chance discuss talk conversation contribute support goal opportunity role company
    able way data system service software code engineering project tool application
    platform solution process align aligned feel feels seem relevant similar closely directly
    natural fit mirror relate related connect""".split()
)


def _check_letter_claims(clause: str, support_text: str, names: Iterable[str]) -> list[Finding]:
    """A clause that claims experience must stay close to the bullets it draws on."""
    skip = {stem(w) for n in names for w in _words(n)} | _FRAMING
    toks = {t for t in _content_tokens(clause) if t not in skip}
    if not toks:
        return []
    novel = toks - _content_tokens(support_text)
    ratio = len(novel) / len(toks)
    if ratio > LETTER_NOVELTY_LIMIT:
        detail = f"experience claim not supported by your bullets ({ratio:.0%} new words)"
        return [Finding("novelty", BLOCK, ", ".join(sorted(novel)[:6]), detail)]
    if ratio >= STRETCH_FROM:
        detail = f"worded beyond your bullets ({ratio:.0%} new words): check it is fair"
        return [Finding("stretch", NOTE, ", ".join(sorted(novel)[:6]), detail)]
    return []


def _supporting(sentence: str, bullets: Sequence[Bullet]) -> list[Bullet]:
    """The bullets a sentence demonstrably draws on: >=2 shared content words, else the best one."""
    toks = _content_tokens(sentence)
    scored = sorted(((len(toks & _content_tokens(b.text)), b) for b in bullets),
                    key=lambda x: -x[0])  # fmt: skip
    strong = [b for n, b in scored if n >= 2]
    return strong or ([scored[0][1]] if scored and scored[0][0] >= 1 else [])


def _claimed_unsupported(
    clause: str, ctx: Context, grounded: str, willingness_only: bool
) -> list[Finding]:
    """Soft clauses may name a skill to learn, never claim to have used it. With
    `willingness_only`, any action verb in the clause counts too ("keen to learn X, used it")."""
    out: list[Finding] = []
    for term in ctx.tech:
        forms = ctx.index.same_forms(term)
        if any(contains(grounded, f) for f in forms):
            continue
        if not any(norm(f) in ctx.posting_terms for f in forms):
            continue
        hit = willingness_only and bool(_DONE.search(clause)) and contains(clause, term)
        for f in forms:
            tail = rf"\W+(?:\w+\W+){{0,1}}{re.escape(f)}(?![\w+#])"
            before = rf"\b{_DONE.pattern[2:-2]}\b(?:\W+\w+){{0,4}}?\W+{re.escape(f)}(?![\w+#])"
            skill_noun = r"(?:experience|expertise|background|skills?|knowledge)\b"
            noun = rf"(?<![\w+#]){re.escape(f)}\s+{skill_noun}"
            if (
                re.search(before, clause, re.I)
                or re.search(_HAVE_SKILL + tail, clause, re.I)
                or re.search(noun, clause, re.I)
            ):
                hit = True
        if hit:
            out.append(Finding("claimed", BLOCK, term, "claims experience the resume lacks"))
    return out


def _gap_contradiction(clause: str, ctx: Context) -> list[Finding]:
    """Saying "I haven't used X" about a skill the resume lists is wrong in the other direction."""
    m = _GAP.search(clause)
    if not m:
        return []
    tail = " ".join(clause[m.end() :].split()[:8])
    out: list[Finding] = []
    for term in ctx.tech:
        forms = ctx.index.same_forms(term)
        if contains(tail, term) and _resume_mentions(ctx, forms):
            out.append(Finding("gap-claim", BLOCK, term,
                               "says you lack a skill that your resume lists"))  # fmt: skip
    return out


def _skills_text(ctx: Context) -> str:
    return " ".join(i for g in ctx.resume.skills for i in g.items)


def _check_clause(
    clause: str,
    sentence_support: list[Bullet],
    bullets: Sequence[Bullet],
    ctx: Context,
    names: list[str],
    pool_orgs: set[str],
) -> list[Finding]:
    support = _supporting(clause, bullets) or sentence_support
    src = " ".join(b.text for b in support)
    skills = _skills_text(ctx)  # a skill the candidate lists is theirs to mention
    tags = " ".join([*(t for b in support for t in b.tags), skills])
    owners = [ctx.owners[b.id] for b in support if b.id in ctx.owners]
    own_names = [x for o in owners for x in (o.company, o.role) if x]  # employer, project, degree
    orgs = {norm(o.company) for o in owners}
    all_names = [*names, *own_names]

    clause = clause.replace("\u2019", "'")
    gap = bool(_GAP.search(clause))
    claim = bool(_CLAIMY.search(_GROWING.sub("", clause)))
    bridge = bool(_BRIDGE.search(clause))
    willing = bool(_WILL.search(clause)) or bridge
    soft = gap or (willing and (not claim or bridge))
    subjects = [re.escape(n) for n in names if n]  # the company, the posting's title
    about = (r"(?:the|this|these|those)\s+(?:role|position|job|posting|opportunity|team|company|"
             r"stack|platform|business|needs?|work (?:at|here|you)|problems?|challenges?)")
    named = f"(?:the\\s+)?(?:{'|'.join(subjects)})" if subjects else "(?!)"
    starts_about_role = bool(re.match(rf"^\W*(?:{about}|your|their|{named})\b", clause, re.I))
    fits_role = bool(re.match(r"^\W*(?:(?:also|directly)\s+)?" + _FITS, clause, re.I))
    about_role = not _FIRST.search(clause) and (starts_about_role or fits_role)
    relaxed = "soft" if soft else ("role" if about_role else "")

    # "your pipelines that move data into MySQL" describes the employer, not the candidate
    scan = re.sub(r"\byour\b[^,;.]*", " ", clause, flags=re.I)
    out: list[Finding] = []
    out += _check_numbers(clause, src)
    tech, done = _check_tech(scan, src, tags, ctx, relaxed)
    out += tech
    out += _check_entities(scan, src, tags, all_names, ctx, done)
    if scan != clause:
        out += _claimed_unsupported(clause, ctx, f"{src} {tags}", False)
    out += _check_employers(clause, orgs if support else pool_orgs, ctx)
    if not soft and not about_role:  # ownership only matters when the clause claims past work
        out += _check_verbs(clause, src)
    role_text = " ".join(own_names)
    if about_role:
        role_text += " " + " ".join(names)  # the posting's own title is fine to repeat
    if not about_role:  # "millions of events" describes the employer's scale, not the candidate's
        out += _check_scope_titles(clause, src, role_text)
    out += _check_direction(clause, src)
    out += _check_years(clause, src, None)
    out += _check_outcomes(clause, src)
    if soft:
        if not gap:  # "I haven't used X" is a denial, not a claim
            only_willing = willing and not bridge
            out += _claimed_unsupported(clause, ctx, f"{src} {tags}", only_willing)
        out += _gap_contradiction(clause, ctx)
    elif claim and not about_role:
        out += _check_letter_claims(clause, f"{src} {tags}", all_names)
    if _TAIL.match(clause):
        out += _check_tail(clause, src, all_names)
    if _REFLECT.match(clause):
        out.append(Finding("stretch", NOTE, clause[:60], "reflection beyond your bullets"))
    return out


def verify_letter(
    text: str,
    bullets: Sequence[Bullet],
    ctx: Context,
    allowed_names: Iterable[str] = (),
) -> list[tuple[str, Verdict]]:
    """Check each letter sentence, clause by clause, against the verified bullets it draws on.

    Hard claims stay strict: numbers, technologies, titles, years, ownership verbs and employers
    must be grounded in those bullets (not in the whole pool, which would let facts from
    different jobs be fused). Three kinds of clause get a narrower lane, because they claim
    nothing about the candidate's past: willingness ("keen to learn X"), honest gaps ("I haven't
    used X") and bridges ("my Postgres work carries over to MySQL"), plus statements about the
    role itself. They may name posting skills, but never claim to have used them."""
    names = list(allowed_names)
    pool_orgs = {norm(ctx.owners[b.id].company) for b in bullets if b.id in ctx.owners}
    results: list[tuple[str, Verdict]] = []
    for sentence in split_sentences(text):
        sentence_support = _supporting(sentence, bullets)
        findings: list[Finding] = []
        for clause in split_clauses(sentence):
            findings += _check_clause(clause, sentence_support, bullets, ctx, names, pool_orgs)
        unique = list(dict.fromkeys(findings))
        results.append((sentence, Verdict(tuple(unique))))
    return results
