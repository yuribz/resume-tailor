"""Step 5: a cover letter that sounds like a person, built from verified facts.

How it stays human *and* honest:

1. `letter_plan` turns the match result into labelled facts (with employer/project names),
   strengths, bridges (a related skill the resume has) and gaps (skills it has nothing for).
2. The model writes the whole letter, opening and closing included, in a voice brief that asks
   for specifics, varied sentences and genuine interest. It may admit a gap and offer to learn,
   or bridge from a related skill; it may never claim experience it was not given.
3. `verify_letter` checks every sentence clause by clause. Hard claims (numbers, employers,
   titles, tools, ownership verbs) must be grounded in the facts; willingness, honest gaps,
   bridges and statements about the role get a narrower lane that may name posting skills but
   never claim to have used them. Sentences that fail are deleted, never silently kept.
   A rejected sentence is not just dropped: the model gets one short call to rewrite it using the
   specific findings, and the rewrite is verified the same way.
4. Style problems (clichés, length, every sentence starting with "I", no employer named, a gap
   never addressed, pasted bullets) are measured deterministically and fed back for a retry.
   Nothing the model writes skips step 3.
5. A fixed opening or closing is added only if the model left the role or the invitation out.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from typing import Any

from .letter_plan import Plan, build_plan
from .llm import LLM
from .match import match_all
from .models import Analysis, MatchResult, Posting
from .tailor import TailoredResume
from .terms import contains
from .verify import Context, Finding, verify_letter

MAX_WORDS = 360  # whole letter, salutation and sign-off included
BODY_BUDGET = MAX_WORDS - 12
MIN_WORDS = 140
LONG_SENTENCE = 38
MAX_ATTEMPTS = 3

CLICHES = (
    r"i am writing to", r"i'm writing to", r"passionate", r"excited to apply", r"team player",
    r"hard[- ]working", r"\bdynamic\b", r"go-getter", r"results[- ]driven", r"think outside",
    r"proven track record", r"synerg", r"perfect fit", r"unique opportunity", r"self-starter",
    r"detail[- ]oriented", r"in today's", r"fast-paced", r"leverag", r"thrilled",
    r"dream job", r"ideal candidate", r"extensive experience", r"wealth of experience",
    r"highly motivated", r"strong communication skills", r"(fast|quick) learner",
    r"learn\w* quickly", r"picked up .{0,30} quickly",
)  # fmt: skip
_CLICHE_RE = [re.compile(p, re.I) for p in CLICHES]

SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"paragraphs": {"type": "array", "items": {"type": "string"}}},
    "required": ["paragraphs"],
}
SYSTEM = f"""You write the body of a cover letter for one job, as the applicant, in first person.

VOICE
- Sound like a thoughtful person writing to a hiring manager, not a résumé turned into sentences.
  Plain words, contractions are fine, a little warmth, sentences of different lengths.
- Do not start most sentences with "I". Lead with the work, the team or the problem instead.
- For each experience say where it happened (the employer or project, by name, the first time)
  and what it means for THIS role. Use ROLE DETAILS as the thread that ties the letter together.
- 3 or 4 short paragraphs, about 220 to 300 words, never over {BODY_BUDGET}:
  1) why this role at this company, and your most relevant experience;
  2) one or two more experiences, woven into what the role needs;
  3) what you have not done yet (see NOT YET DONE and BRIDGES), said honestly and positively;
  4) one closing sentence inviting a conversation.
- It is fine to write a short sentence of real interest in what the role involves, based on
  ROLE DETAILS. Interest is not experience.

TRUTH (a program checks every sentence and deletes the ones that break these rules)
- Claims about what you have done come ONLY from EXPERIENCE. Keep numbers, tools, employers,
  job titles and ownership verbs (assisted, built, designed, led, managed) as given. You may
  reword, connect and say what they show; you may not add tools, figures, outcomes or scope.
- Never claim experience with anything under NOT YET DONE. For each one write a SEPARATE sentence
  that says you haven't worked with it yet and are keen to learn it. Do not claim to be a quick
  learner or to have learned things fast.
- For BRIDGES you may say your experience with the related tool gives you a foundation for the
  new one. Never say you have used the new one.
- State the fact, then say why it matters for the role. Do not describe what the work "required"
  or "prepared" you for, and add no adjectives the facts lack (scalable, high-performance, complex).
- Keep claims and willingness in separate sentences ("I built X. I'm keen to learn Y.").
- No salutation, no sign-off, no clichés ("passionate", "excited to apply", "team player",
  "proven track record", "fast-paced", "leverage", "I am writing to").
- Respond with JSON only."""


@dataclass(frozen=True)
class LetterResult:
    body: str  # verified sentences only
    text: str  # salutation + body + sign-off
    removed: tuple[tuple[str, tuple[Finding, ...]], ...]  # sentences dropped, with the reasons
    cliches: tuple[str, ...]  # clichés still present after the retries (style note)
    words: int
    attempts: int
    repaired: int = 0  # rejected sentences the model rewrote into something the verifier accepts
    bends: tuple[tuple[str, str], ...] = ()  # (skill, sentence): named to learn or bridge to
    stretches: tuple[tuple[str, str], ...] = ()  # (words, sentence): worded beyond the bullets
    style: tuple[str, ...] = ()  # style problems still present after the retries


def word_count(text: str) -> int:
    return len(text.split())


def find_cliches(text: str) -> list[str]:
    return [m.group(0) for r in _CLICHE_RE for m in [r.search(text)] if m]


# --- prompt -----------------------------------------------------------------------------------


def build_prompt(
    posting: Posting,
    analysis: Analysis,
    plan: Plan,
    problems: list[str] | None = None,
    previous: str = "",
) -> str:
    resp = "\n".join(f"- {r}" for r in analysis.responsibilities[:5]) or "- (not listed)"
    exp = "\n".join(f"F{i + 1}. [{f.where}] {f.bullet.text}" for i, f in enumerate(plan.facts))
    parts = [
        f"Company: {posting.company}\nRole: {posting.title}",
        f"ROLE DETAILS (what the job involves; for interest, never copy, never claim):\n{resp}",
        f"EXPERIENCE (the only things you may claim):\n{exp}",
    ]
    if plan.strengths:
        lines = [f"- Needs: {s.requirement} -> F{s.fact_index + 1}" for s in plan.strengths]
        parts.append("WHAT FITS (connect these to the role):\n" + "\n".join(lines))
    if plan.bridges:
        lines = [
            f"- {b.target}: you have not used it, but you have worked with the related "
            f"{b.have}" + (f" (F{b.fact_index + 1})" if b.fact_index >= 0 else "")
            for b in plan.bridges
        ]
        parts.append("BRIDGES (say your related experience is a foundation):\n" + "\n".join(lines))
    if plan.gaps:
        parts.append(
            "NOT YET DONE (no experience; one separate honest sentence each, keen to learn): "
            + ", ".join(plan.gaps)
        )
    prompt = "\n\n".join(parts)
    if problems:
        prompt += "\n\nYour previous attempt had these problems; fix them:\n" + "\n".join(
            f"- {p}" for p in problems
        )
        if previous:
            prompt += (
                "\n\nYour previous draft, with the rejected sentences already removed. Write the "
                "whole letter again, keeping what worked and repairing the gaps:\n" + previous
            )
    return prompt


def _draft(llm: LLM, prompt: str, label: str) -> str:
    data = llm.chat_json(SYSTEM, prompt, SCHEMA, label=label)
    paras = data.get("paragraphs")
    if not isinstance(paras, list):
        return ""
    return "\n\n".join(" ".join(p.split()) for p in paras if isinstance(p, str) and p.strip())


# --- fixed fallbacks --------------------------------------------------------------------------


def opening(posting: Posting) -> str:
    """Claim-free sentence, used only if the model's letter never names the role or company."""
    return f"I am applying for the {posting.title} role at {posting.company}."


CLOSING = "I look forward to hearing from you, and I am happy to answer any questions."
_INVITE = re.compile(
    r"\b(talk|discuss|conversation|chat|hear from you|speak|meet|next steps|connect|questions)\b",
    re.I,
)


def assemble(body: str, name: str, intro: str = "", closing: str = "") -> str:
    parts = ["Dear Hiring Team,", intro, body, closing, f"Sincerely,\n{name}"]
    return "\n\n".join(p for p in parts if p)


def _names_role(paragraph: str, posting: Posting) -> bool:
    return contains(paragraph, posting.company) or contains(paragraph, posting.title)


# --- evaluation -------------------------------------------------------------------------------


def _fit(paragraphs: list[list[str]]) -> list[list[str]]:
    """Drop text until the body fits, keeping the opening sentence and the closing invitation:
    middle paragraphs go first, then the sentence before the last one."""

    def words(i: int) -> int:
        return sum(word_count(s) for s in paragraphs[i])

    while paragraphs and sum(words(i) for i in range(len(paragraphs))) > BODY_BUDGET:
        n = len(paragraphs)
        middle = list(range(1, n - 1))
        multi_mid = [i for i in middle if len(paragraphs[i]) > 1]
        if multi_mid:
            paragraphs[max(multi_mid, key=words)].pop()
        elif middle:
            paragraphs.pop(max(middle, key=words))
        else:
            multi = [i for i in range(n) if len(paragraphs[i]) > 1]
            if not multi:
                paragraphs.pop(max(range(n), key=words))
                continue
            i = max(multi, key=words)
            keep_last = i == n - 1 and (n > 1 or len(paragraphs[i]) > 2)
            paragraphs[i].pop(-2 if keep_last else -1)
    return paragraphs


@dataclass
class _Slot:
    """One sentence of a draft, in place. No findings means it passed verification."""

    text: str
    findings: tuple[Finding, ...] = ()
    repaired: bool = False

    @property
    def ok(self) -> bool:
        return not self.findings


@dataclass
class _Attempt:
    slots: list[list[_Slot]]
    bends: list[tuple[str, str]]
    stretches: list[tuple[str, str]]
    cliches: list[str]
    style: list[str]
    problems: list[str]

    @property
    def kept(self) -> list[list[str]]:
        paras = [[s.text for s in p if s.ok] for p in self.slots]
        return [p for p in paras if p]

    @property
    def removed(self) -> list[tuple[str, tuple[Finding, ...]]]:
        return [(s.text, s.findings) for p in self.slots for s in p if not s.ok]

    @property
    def repaired(self) -> int:
        return sum(1 for p in self.slots for s in p if s.repaired)


def _norm_text(s: str) -> str:
    return " ".join(re.findall(r"[a-z0-9+#.]+", s.lower()))


def style_problems(kept: list[list[str]], plan: Plan, posting: Posting) -> list[str]:
    """Deterministic checks for the things that make a letter read as flat or generic."""
    sentences = [s for p in kept for s in p]
    body = " ".join(sentences)
    words = word_count(body)
    out: list[str] = []
    if words > BODY_BUDGET:
        out.append(f"too long ({words} words); keep it under {BODY_BUDGET}")
    elif sentences and words < MIN_WORDS:
        out.append(
            f"too short ({words} words); say what each experience means for this role, "
            "aiming for 220 to 300 words"
        )
    if kept and not _names_role(" ".join(kept[0]), posting):
        out.append(f"the first paragraph should say why this role at {posting.company}")
    if plan.owners and not any(contains(body, o) for o in plan.owners):
        out.append("name where the experience happened: " + ", ".join(plan.owners[:3]))
    starts = sum(1 for s in sentences if re.match(r"I(\b|['\u2019])", s))
    if len(sentences) >= 4 and starts / len(sentences) > 0.5:
        out.append(
            f"{starts} of {len(sentences)} sentences start with 'I'; open some with the work, "
            "the team or the problem"
        )
    missed = [g for g in plan.gaps if not contains(body, g)]
    if missed:
        out.append(
            "say honestly, in its own sentence, that you haven't worked with "
            + ", ".join(missed)
            + " yet and are keen to learn"
        )
    pasted = [
        s
        for s in sentences
        for f in plan.facts
        if len(s.split()) > 6
        and SequenceMatcher(None, _norm_text(s), _norm_text(f.bullet.text)).ratio() > 0.85
    ]
    if pasted:
        out.append(f'do not paste bullets; retell this in your own words: "{pasted[0][:70]}"')
    long = [s for s in sentences if word_count(s) > LONG_SENTENCE]
    if long:
        out.append(f'split this long sentence: "{long[0][:70]}..."')
    return out


def _explain(findings: tuple[Finding, ...]) -> str:
    return "; ".join(f"{f.kind} {f.claim!r}: {f.detail}" for f in findings[:3])


def _judge(
    slots: list[list[_Slot]], plan: Plan, posting: Posting
) -> tuple[list[str], list[str], list[str]]:
    """(cliches, style problems, everything to feed back to the model) for the current slots."""
    kept = [[s.text for s in p if s.ok] for p in slots]
    kept = [p for p in kept if p]
    removed = [(s.text, s.findings) for p in slots for s in p if not s.ok]
    cliches = find_cliches(" ".join(s for p in kept for s in p))
    style = style_problems(kept, plan, posting)
    problems: list[str] = []
    if removed:
        why = "; ".join(f'"{t[:90]}" ({_explain(fs)})' for t, fs in removed)
        problems.append(
            "these sentences were deleted because they claim things EXPERIENCE does not support "
            "(keep the verbs and wording of the bullet; a skill to learn goes in its own sentence, "
            "never joined to something you did): " + why
        )
    if cliches:
        problems.append("remove these clichés: " + ", ".join(sorted(set(cliches))))
    return cliches, style, problems + style


def _evaluate(
    body: str, plan: Plan, ctx: Context, allowed: list[str], posting: Posting
) -> _Attempt:
    facts = [f.bullet for f in plan.facts]
    slots: list[list[_Slot]] = []
    notes: dict[str, list[tuple[str, str]]] = {"bend": [], "stretch": []}
    for para in body.split("\n\n"):
        row: list[_Slot] = []
        for sentence, verdict in verify_letter(para, facts, ctx, allowed):
            row.append(_Slot(sentence, tuple(verdict.blocks)))
            if verdict.ok:
                for f in verdict.findings:
                    if f.kind in notes:
                        notes[f.kind].append((f.claim, sentence))
        if row:
            slots.append(row)
    return _finish(_Attempt(slots, notes["bend"], notes["stretch"], [], [], []), plan, posting)


def _finish(a: _Attempt, plan: Plan, posting: Posting) -> _Attempt:
    a.cliches, a.style, a.problems = _judge(a.slots, plan, posting)
    return a


REPAIR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {"sentence": {"type": "string"}},
    "required": ["sentence"],
}
REPAIR_SYSTEM = """You repair ONE sentence of a cover letter that a fact checker rejected.
Rewrite it so it passes, keeping as much of its meaning and warmth as the facts allow:
- Say what the person did using the verbs, tools, numbers and employer names in EXPERIENCE only;
  copy a verb such as "built" or "led" from the fact instead of a stronger one.
- Drop every adjective, outcome and claim EXPERIENCE does not contain (scalable, complex).
- Something about the employer or role (their needs, their scale) is fine as long as it is not
  presented as the person's own experience.
- A skill the person lacks may only appear as "I haven't worked with X yet, but I'm keen to
  learn it".
- One or two plain sentences, first person, no clichés. If it cannot be saved, return an empty
  string.
Respond with JSON only."""
MAX_REPAIRS = 3


def _repeats(sentence: str, others: list[str], plan: Plan) -> bool:
    """Does `sentence` re-state a fact another sentence already tells? Only fact words count, so
    two "I haven't worked with X yet" sentences about different tools are not repeats."""
    vocab = {w for f in plan.facts for w in re.findall(r"[a-z0-9+#]{3,}", f.bullet.text.lower())}

    def facts(s: str) -> set[str]:
        return set(re.findall(r"[a-z0-9+#]{3,}", s.lower())) & vocab

    mine = facts(sentence)
    told = set().union(*(facts(o) for o in others))
    return len(mine) >= 4 and len(mine & told) / len(mine) >= 0.8


def _repair_prompt(
    posting: Posting, plan: Plan, before: str, slot: _Slot, after: str, used: list[str]
) -> str:
    exp = "\n".join(f"F{i + 1}. [{f.where}] {f.bullet.text}" for i, f in enumerate(plan.facts))
    return (
        f"Company: {posting.company}\nRole: {posting.title}\n\nEXPERIENCE:\n{exp}\n\n"
        f"Sentence before it: {before or '(none)'}\nSentence after it: {after or '(none)'}\n"
        "Already in the letter, so do not repeat any of it:\n"
        + "\n".join(f"- {u}" for u in used)
        + "\n\n"
        f"REJECTED SENTENCE: {slot.text}\nWhy it was rejected: {_explain(slot.findings)}"
    )


def _repair(
    attempt: _Attempt,
    llm: LLM,
    plan: Plan,
    ctx: Context,
    allowed: list[str],
    posting: Posting,
    label: str,
) -> _Attempt:
    """Give each rejected sentence one rewrite. The rewrite is verified exactly like the
    original, so a repair can only add what the verifier would have let the model say anyway."""
    facts = [f.bullet for f in plan.facts]
    done = 0
    for para in attempt.slots:
        for i, slot in enumerate(para):
            if slot.ok or done >= MAX_REPAIRS:
                continue
            done += 1
            before = para[i - 1].text if i else ""
            after = para[i + 1].text if i + 1 < len(para) else ""
            used = [s.text for p in attempt.slots for s in p if s.ok]
            data = llm.chat_json(
                REPAIR_SYSTEM,
                _repair_prompt(posting, plan, before, slot, after, used),
                REPAIR_SCHEMA,
                label=f"{label} repair {done}",
            )
            new = " ".join(str(data.get("sentence", "")).split())
            if not new or find_cliches(new) or _repeats(new, used, plan):
                continue
            checked = verify_letter(new, facts, ctx, allowed)
            if checked and all(v.ok for _, v in checked):
                para[i] = _Slot(new, (), True)
                for s, v in checked:
                    for f in v.findings:
                        if f.kind == "bend":
                            attempt.bends.append((f.claim, s))
                        elif f.kind == "stretch":
                            attempt.stretches.append((f.claim, s))
    return _finish(attempt, plan, posting)


def _frame(kept: list[list[str]], posting: Posting) -> tuple[str, str]:
    """(opening to prepend, closing to append): fixed text, only if the model left them out."""
    intro = "" if kept and _names_role(" ".join(kept[0]), posting) else opening(posting)
    last = " ".join(kept[-1]) if kept else ""
    closing = "" if _INVITE.search(last) else CLOSING
    return intro, closing


def write_letter(
    posting: Posting,
    analysis: Analysis,
    tailored: TailoredResume,
    ctx: Context,
    llm: LLM,
    match: MatchResult | None = None,
) -> LetterResult:
    """Draft, verify, repair rejected sentences, and feed back what is left (up to 3 drafts).

    The result is the draft with the fewest problems (ties: the longer one). Whatever the model
    wrote, drafts and repairs alike, is verified; nothing is appended after verification except
    the fixed frame sentences."""
    match = match or match_all(analysis, ctx.resume, date.today())
    plan = build_plan(tailored, analysis, match, ctx.resume)
    allowed = [posting.company, posting.title, tailored.contact.name]
    problems: list[str] = []
    previous = ""
    drafts: list[_Attempt] = []
    for attempt in range(MAX_ATTEMPTS):
        prompt = build_prompt(posting, analysis, plan, problems, previous)
        body = _draft(llm, prompt, f"letter {attempt + 1}")
        ev = _evaluate(body, plan, ctx, allowed, posting)
        if ev.removed:
            ev = _repair(ev, llm, plan, ctx, allowed, posting, f"letter {attempt + 1}")
        drafts.append(ev)
        problems = ev.problems
        previous = "\n\n".join(" ".join(p) for p in ev.kept)
        if not problems:
            break

    def quality(d: _Attempt) -> tuple[int, int]:
        words = sum(word_count(x) for para in d.kept for x in para)
        return (-(2 * len(d.removed) + 2 * len(d.cliches) + len(d.style)), words)

    best = max(drafts, key=quality)
    kept = _fit([list(p) for p in best.kept])
    intro, closing = _frame(kept, posting)
    final = "\n\n".join(" ".join(p) for p in kept)
    full = assemble(final, tailored.contact.name, intro, closing)
    return LetterResult(
        body=final,
        text=full,
        removed=tuple(best.removed),
        cliches=tuple(sorted(set(find_cliches(final)))),
        words=word_count(full),
        attempts=len(drafts),
        repaired=best.repaired,
        bends=tuple(dict.fromkeys(best.bends)),
        stretches=tuple(dict.fromkeys(best.stretches)),
        style=tuple(style_problems(kept, plan, posting)),
    )

