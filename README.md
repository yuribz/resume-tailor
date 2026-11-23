# resume-tailor

A personal tool I built for my own job search and I'm sharing as a working example, not as a
product or an installable package. It takes one posting from my [jobpoller](https://github.com/yuribz/jobpoller)
queue and my master resume, and prepares a tailored resume and cover letter **for me to read and
submit by hand**, using a local model through Ollama.

It only reorders, emphasizes and verifiably rewords what the master resume already says. It never
invents a skill, employer, title, date or claim. Nothing it does submits or sends anything: no
logins, no applications, no resume leaving the machine.

```
posting (jobpoller id, ATS URL, or text file)
   -> analyze (LLM)  -> match (code)  -> tailor (code, optional LLM)  -> verify (code)  -> letter (LLM + code)
   -> output/<company>-<title>-<id>/   resume + cover letter + a report of everything that needs my eyes
```

## Design constraints

These are deliberate and enforced by code and tests:

- **Truthfulness is checked by code, not by asking a model.** Every generated line is compared to
  the one master bullet it claims to come from: numbers, technologies, employers, titles, dates,
  ownership verbs and scope words. See [How it stays truthful](#how-it-stays-truthful).
- **Blocked rewrites never reach the resume.** If a rewrite fails verification, the original bullet
  stays and the rewrite is shown in `review`. Only an explicit `--accept <bullet-id>` overrides that.
- **Preview, then approve.** `tailor` prints what it did; `review` shows gaps, deal-breakers,
  flagged lines and removed letter sentences, original beside rewrite. Rewording is opt-in
  (`--rephrase`); by default bullets are selected and ordered, never reworded.
- **Local only.** The only network calls are to Ollama on localhost and, if you use `--url`, the
  public Greenhouse / Lever / Ashby posting endpoints. The master resume is only ever sent to the
  local model.
- **Nothing is submitted.** There is no code path that applies, logs in, or sends a message.
- **Offline tests.** HTTP is mocked with `httpx.MockTransport` and the model is faked.

## What's in it

| Area | Modules |
|---|---|
| Input | `sources.py` (jobpoller `show --json`, ATS URL, text file), `models.py` (`Posting` and friends), `resume_io.py` (validated master resume), `importer.py` (draft a master from text) |
| Understand the posting | `analyze.py` (quote-verified requirements, regex deal-breakers), `terms.py` (normalization, aliases, word-boundary matching), `match.py` (deterministic requirement matching) |
| Tailor | `tailor.py` (select, order, optionally rephrase), `verify.py` (the truthfulness checks), `letter.py` and `letter_plan.py` (cover letter from labelled facts, sentence by sentence) |
| Model | `llm.py` (cached, streaming Ollama client with JSON-schema output), `cache.py`, `compare.py` (same job through several models) |
| Output | `render.py` (plain Markdown/PDF), `htmlrender.py` (optional HTML/CSS templates), `outputs.py` (files, state, idempotency), `report.py` (`review`) |
| Wiring | `cli.py`, `pipeline.py`, `config.py`, `doctor.py` (the `init` checklist) |

About 5k lines of typed Python with 356 offline tests. Verification, matching, parsing and rendering
are pure functions, so they test without I/O.

## How it connects to jobpoller

[jobpoller](https://github.com/yuribz/jobpoller) finds and ranks postings and queues the good ones
for me to read. resume-tailor is the next step for a posting I decide to pursue:
`resume-tailor tailor --job-id 14` runs `jobpoller show 14 --json` and reads the posting from that
JSON contract. It never opens jobpoller's database. jobpoller is optional: `--url` and `--file`
work without it. The `llm.profile` presets (`light`, `balanced`, `heavy`) mirror jobpoller's.

## How it was built

Most of the code was written with [Claude Code](https://claude.com/claude-code), working under the
rules in [CLAUDE.md](CLAUDE.md): the hard constraints above, the architecture to keep, and gates
(`ruff`, `mypy --strict`, `pytest`) that must pass before every commit. I set the design, reviewed
the changes, and kept the history in small single-purpose commits.

## Try it yourself

You need:

- Python 3.10+.
- [Ollama](https://ollama.com) running on `http://localhost:11434` with a model pulled (the default
  `heavy` profile uses `qwen3:14b`, about 9 GB; `llm.profile: light` uses a 4B model for machines
  without a discrete GPU).
- A job posting. Optionally a [jobpoller](https://github.com/yuribz/jobpoller) queue for `--job-id`;
  otherwise use `--url` or `--file`.
- Your own resume. This repo contains only a fictional sample.
- Optional: `pdftotext` to inspect the PDFs; the `html` extra (jinja2 + WeasyPrint, which needs
  Pango on the system) for styled templates.

```sh
git clone <this repo> && cd resume-tailor
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'                  # httpx, PyYAML, fpdf2 + dev tools; '.[html]' adds templates
ollama pull qwen3:14b
cp config.example.yaml config.yaml       # then edit llm.profile and paths
resume-tailor init                       # checklist: config, master resume, Ollama, model, jobpoller
```

Add your resume. Write it as structured YAML (see [`tests/fixtures/sample_resume.yaml`](tests/fixtures/sample_resume.yaml))
at `resume/master.yaml`, or draft it from text and correct the draft:

```sh
resume-tailor import my-resume.md        # writes resume/master.draft.yaml; never touches your master
# read it against your resume, fix it, then:
mv resume/master.draft.yaml resume/master.yaml
```

Run it:

```sh
resume-tailor tailor --url https://jobs.lever.co/acme/1234     # or --job-id 14, or --file job.txt
resume-tailor review output/acme-backend-engineer-1234
```

`resume/`, `output/`, `config.yaml`, caches and generated files are gitignored. Only
`config.example.yaml` and the fictional sample are committed. The example config uses placeholders:
edit `llm`, `resume`, and the `jobpoller` section for your setup before trusting the output.

Run the checks:

```sh
ruff check . && mypy --strict resume_tailor && pytest
```

`tailor` writes `output/<company>-<title>-<id>/`:

| File | What it is |
|---|---|
| `resume.md`, `resume.pdf` | Tailored resume. Single column, plain headings, no tables or icons. |
| `cover_letter.md`, `cover_letter.pdf` | About 150 to 330 words, in a human voice. Every sentence checked. |
| `match.md` | Requirements vs your evidence, gaps, deal-breakers, flagged and removed lines, and the letter sentences that bend or stretch. |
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

| Profile | Model | Window | Measured on one machine (16 GB discrete GPU) |
|---|---|---|---|
| `light` | qwen3:4b | 4096 | ~100 tokens/s; reads seniority less reliably |
| `balanced` | qwen3:8b | 6144 | ~50 tokens/s |
| `heavy` | qwen3:14b | 8192 | ~43 tokens/s; a full `tailor` run is 25–35 s |

CPU-only speed has **not** been measured. Runs are cached per model call and per result, so an
interrupted run resumes and an unchanged rerun does nothing. Use `compare` to measure on your
hardware before choosing.

## Idempotency

`tailor` reuses `output/<dir>` when the resume file, posting text, model, window, temperature,
options, prompts, **source code** and the current month are unchanged. Use `--force` to rebuild.

## Testing

Tests are offline. The verifier's tests include an adversarial bank, a generated mutation of every
sample bullet, and a deliberately malicious fake model. Job-posting fixtures are invented
(fictional companies). Before trusting a change to a check, delete the check and confirm a test
fails. Manual verification against real services: [`docs/SMOKE_TEST.md`](docs/SMOKE_TEST.md).

## Caveats

- The verifier is strict but not perfect; see **Known limits**. Read the output before you submit it.
- Developed and run on Linux with Ollama; other platforms are untested.
- CPU-only speed is unmeasured.
- This is a personal tool. Issues and PRs may go unanswered.

## License

[MIT](LICENSE)
