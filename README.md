# resume-tailor

A local CLI companion to jobpoller. Give it one job posting
and your master resume; it prepares a tailored resume and cover letter **for you to review and
submit by hand**, using a local model through Ollama.

It never submits anything, never logs in anywhere, and never sends your resume off the machine.

## The rule everything else serves

**Nothing in the output may be something your master resume doesn't say.** The model can select,
order and (opt-in) reword. It cannot add an employer, title, date, degree, skill, number or
technology. A skill the posting wants and you lack is reported as a gap.

That is enforced by plain code, not by asking a model. See [How it stays truthful](#how-it-stays-truthful).

## Setup

```sh
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
ollama pull qwen3:14b            # the heavy profile; see Profiles below
cp config.example.yaml config.yaml
.venv/bin/resume-tailor init     # checklist: config, master resume, Ollama, model, jobpoller
```

Requires Python 3.10+, Ollama on `http://localhost:11434`, and (optional) `pdftotext` to inspect PDFs.
Dependencies: `httpx`, `PyYAML`, `fpdf2` (PDF without a system binary).

## Quick start

```sh
resume-tailor import my-resume.md          # drafts resume/master.draft.yaml for you to correct
# edit the draft, then: mv resume/master.draft.yaml resume/master.yaml
resume-tailor tailor --url https://jobs.lever.co/acme/1234     # or --job-id 14, or --file job.txt
resume-tailor review output/acme-backend-engineer-1234
```

`tailor` writes `output/<company>-<title>-<id>/`:

| File | What it is |
|---|---|
| `resume.md`, `resume.pdf` | Tailored resume. Single column, plain headings, no tables or icons. |
| `cover_letter.md`, `cover_letter.pdf` | About 150 to 330 words, in a human voice. Every sentence checked. |
| `match.md` | Requirements vs your evidence, gaps, deal-breakers, flagged and removed lines, and the letter sentences that bend or stretch (see below). |
| `state.json` | What `review` reads. |

## Commands

| Command | Purpose |
|---|---|
| `init [--profile light\|balanced\|heavy]` | Setup checklist with the exact command to fix each failure. |
| `import FILE [--out PATH] [--force]` | Draft the master YAML from text. A draft you must review; never overwrites your master. |
| `tailor (--job-id N \| --url URL \| --file F)` | Run the pipeline. Options: `--rephrase`, `--accept IDS`, `--suggest`, `--no-letter`, `--force`. |
| `review DIR` | Gaps, deal-breakers, flagged lines and removed letter sentences. |
| `compare --models a,b[,c] (source)` | Same job through several models: selection, flags, speed. |
| `match (source) [--suggest]` | Analyze + match only; prints the requirement table. |
| `posting (source)` | Print the normalized posting (no model). |

Sources: `--job-id N` runs `jobpoller show N --json` (read-only; its database is never opened),
`--url` fetches the public Greenhouse / Lever / Ashby endpoint, `--file` reads pasted text
(`--company`, `--title` to label it).

## Master resume

Structured YAML, not prose, so the model selects facts instead of rewriting a blob.
See [`tests/fixtures/sample_resume.yaml`](tests/fixtures/sample_resume.yaml) (a fictional person).

```yaml
contact: {name: ..., location: ..., email: ..., phone: ..., links: [...]}
summary: ...
skills:
  - {group: Languages, items: [Python, SQL, Go]}
experience:
  - id: acme                    # ids are unique across the whole file
    role: Software Engineer
    company: Acme Corp
    start: 2021-06              # YYYY or YYYY-MM
    end: present
    bullets:
      - id: acme-1              # stable: tailored lines keep this as source_bullet_id
        text: Built FastAPI microservices handling 2M requests per day on PostgreSQL.
        tags: [python, fastapi, postgresql]
education: [...]   projects: [...]   certifications: [...]
aliases:                        # optional: your own vocabulary
  - [PostgreSQL, Pg]                       # same thing: counts as covered
  - related: [event-driven, pipelines]     # overlapping: counts as partial only
```

## Pipeline

```
input -> analyze -> match -> tailor -> verify -> letter -> output
         (LLM)      (code)   (code)     (code)    (LLM + code)
```

1. **Analyze** (LLM, JSON-schema output). Requirements, each with a verbatim quote from the posting.
   A requirement whose quote isn't in the posting is dropped and listed. Clearance, citizenship and
   sponsorship limits are found by regex, independent of the model.
2. **Match** (code). Terms are looked up in your skills, tags and bullet text with word-boundary
   matching (`Java` never matches `JavaScript`, `Go` is not the word "go"). Covered / partial / gap /
   your call. Multi-skill requirements need all skills unless the posting itself offers options.
   Years of experience are estimated from dated roles and flagged "check". The model may *suggest*
   links for gaps; suggestions never change a status.
3. **Tailor** (code, optional LLM). Picks and orders bullets by verified evidence. Select-only by
   default: wording stays yours. `--rephrase` lets the model reword, and every rewrite is verified.
4. **Verify** (code). See below.
5. **Letter**. See [Cover letter](#cover-letter).

## Cover letter

The model writes the whole letter, and every sentence it writes is verified. It gets more than
bullets: each fact is labelled with where it happened (employer, role, dates, or project), the
posting's responsibilities are given as the thread to tie the facts to, and the match result says
which required skills you cover, which you only touch through a related skill, and which you lack.

- **Names stay in.** Employers, projects and schools that own a fact may be named.
- **Honest gaps.** For a skill the posting wants and you lack, the letter may say *"I haven't
  worked with Terraform yet, but I'm keen to learn it."* It may never claim to have used it, nor
  call you a quick learner.
- **Bridges.** For a skill where you have a related one (PostgreSQL for MySQL), it may say your
  PostgreSQL work carries over. Both lists appear in `match.md` under *skills it names without
  claiming them*, so you can decide whether you are comfortable saying it.
- **Interest is allowed.** Statements about what the role involves and why it appeals are not
  experience claims, and may mention posting skills.
- **Rejected sentences are repaired, not just dropped.** Each gets one short rewrite using the
  specific finding ("verb 'designed': your bullet says 'built'"), and the rewrite is verified the
  same way. What still fails is deleted and listed in `match.md`.
- **Style is measured.** Clichés, length, sentences that all start with "I", a letter that never
  names an employer, a gap it never addresses and pasted bullets all send the draft back (up to 3
  drafts; the best is kept).
- **A fixed opening or closing is added only if the model left the role or an invitation out.**
- **Stretches are flagged, not hidden.** Wording that goes past your bullets without breaking a
  number, tool, title or employer (for example a reflection like "which gave me insight into X")
  is allowed but listed in `match.md` under *worded beyond your bullets*.

## How it stays truthful

The verifier compares each generated line to the **one** master bullet it claims to come from. No
model is asked whether a line is true. It checks:

- **Numbers and units** (`3 engineers` → `10 engineers`, `2M requests` → `2M users`, invented `5x`).
- **Technologies and names**, separating *only in the posting* from *in another bullet*.
- **Employers, schools, titles, years** (a bullet can't move to a different job).
- **Ownership verbs** on two ladders that may only stay level or go down:
  technical `assisted < built < designed`, people `mentored < led < managed`.
- **Scope inflators** (`entire`, `company-wide`, `dozens`), **direction** (`reduced` vs `increased`).
- **Novelty**: more than 35% new content words flags the line, which catches invented prose that
  avoids every typed check. In the letter the bar is 45% per clause, with generic words (*data*,
  *systems*, *experience*) not counted, and an outcome tacked onto a fact (`, ensuring ...`) is held
  to 25%.

A blocked rewrite never reaches the resume: your original bullet stays and the rewrite is shown in
`review`. `--accept bullet-id` overrides that explicitly.

**Known limits:** a paraphrase that reuses only source words but shifts meaning, and verbs not on a
ladder, are not caught. In the letter, a sentence that claims past work in words the checker does
not recognise as a claim is not caught either; the `match.md` lists exist so you can read the risky
ones. That is why rewording is opt-in and `review` shows original and rewrite
side by side. Read the output before you submit it.

## HTML/CSS templates

The default PDF is plain on purpose. For a styled resume, bring your own HTML + CSS:

```sh
pip install -e '.[html]'                       # jinja2 + weasyprint (local, no browser)
resume-tailor tailor --job-id 14 --template modern    # built-in styled template
```

Your own: make `resume/templates/<name>/resume.html` and `style.css` (gitignored with `resume/`),
then `--template <name>`, or set `tailor.template` / `tailor.template_dir` in `config.yaml`.
`--template ""` goes back to the plain layout. Output adds `resume.html` next to `resume.pdf`.

The template is Jinja2 (sandboxed, auto-escaped, undefined names are errors). Available data:
`name`, `contact_line`, `contact{location,email,phone,links}`, `summary`,
`skills[{group,items}]`, `roles[{role,company,location,start,end,dates,bullets}]`,
`projects[{name,link,bullets}]`, `education[{degree,school,dates}]`,
`certifications[{name,issuer,date,line}]`, and `css`. Put `<style>{{ css }}</style>` in the page.
`bullets` are plain strings that already passed the verifier, so a template can style and arrange
the resume but cannot add a claim to it.

One-page fit works by CSS variables the tool defines in `css`: `--scale` (font), `--gap`
(spacing), `--margin`, `--top`. Write sizes as `calc(10pt * var(--scale))` and spacing as
`calc(6pt * var(--gap))`; the tool tries tighter values until it fits. A template that ignores them
still renders, but cannot shrink, and you get a "pages > 1" warning. The tool also sets `@page`
(Letter, margins from the variables). Keep it one column, no tables or images, and avoid
`Helvetica` in `font-family` (fontconfig can map it to a bitmap font): use `Liberation Sans`,
`Arial`, `DejaVu Sans`. Editing a template regenerates affected outputs on the next run.

## Profiles

`llm.profile` mirrors jobpoller's. Any explicit `llm.*` key overrides the preset.

| Profile | Model | Window | Measured here (RX 7900 GRE) |
|---|---|---|---|
| `light` | qwen3:4b | 4096 | ~100 tokens/s; reads seniority less reliably |
| `balanced` | qwen3:8b | 6144 | ~50 tokens/s |
| `heavy` | qwen3:14b | 8192 | ~43 tokens/s; a full `tailor` run is 25–35 s |

CPU-only speed (the laptop) has **not** been measured. Runs are cached per model call and per
result, so an interrupted run resumes and an unchanged rerun does nothing. Use `compare` to measure
on your hardware before choosing.

## Idempotency

`tailor` reuses `output/<dir>` when the resume file, posting text, model, window, temperature,
options, prompts, **source code** and the current month are unchanged. Use `--force` to rebuild.

## Development

```sh
.venv/bin/ruff check . && .venv/bin/mypy --strict resume_tailor && .venv/bin/pytest
```

Tests are offline: HTTP is mocked with `httpx.MockTransport` and the model is faked. Nothing in
the repo is personal: `resume/`, `output/`, `config.yaml`, caches and generated files are
gitignored. The verifier's tests include an adversarial bank, a generated mutation of every sample
bullet, and a deliberately malicious fake model. Before trusting a change to a check, delete the
check and confirm a test fails.

Manual verification against real services: [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md).

## License

MIT — see [`LICENSE`](LICENSE).
