# Smoke-test checklist

Automated tests never touch the network or a real model. Run this by hand after changes to the
prompts, adapters, or Ollama/model versions. Use a scratch folder with its own `config.yaml`.

## 0. Environment
- [ ] `ollama list` shows the model(s) for your profile.
- [ ] `resume-tailor init` is all `[ok]` (jobpoller may be `[warn]`).

## 1. Sources (one real posting each; no model needed)
- [ ] `posting --url <greenhouse apply link>`: title, company, location, readable plain text.
- [ ] `posting --url <lever link>`: requirements section present (Lever keeps them in `lists`).
- [ ] `posting --url <ashby link>`: text present.
- [ ] `posting --file job.txt --company X`: text echoed.
- [ ] `posting --job-id N`: works; afterwards jobpoller's `.sqlite3` and queue file are unchanged
      apart from jobpoller's own first-open housekeeping (`sha256sum` before/after, run twice).
- [ ] `posting --url https://www.linkedin.com/...` fails with a message pointing to `--file`.

## 2. Import (your real resume, in a private folder)
- [ ] `import resume.md` writes `master.draft.yaml`; it refuses to overwrite without `--force`
      and never writes the master file.
- [ ] Read the draft against your resume. Every `# CHECK` / `# WARNING` line is explained.
- [ ] No role, bullet, education entry or date is missing; dates read `YYYY-MM`.
- [ ] Save as `master.yaml`; `init` shows your role and bullet counts.

## 3. Tailor
- [ ] `tailor --url ...` prints a review and writes the five files and `state.json`.
- [ ] Each resume bullet equals a bullet in your master (select-only), in a sensible order.
- [ ] Skills section lists every skill from your master, reordered, none added.
- [ ] `resume.pdf` is one page (or close), `pdftotext resume.pdf -` reads in order, and no
      character is replaced by `?`.
- [ ] Cover letter: names the role and company, under 250 words, no sentence claims anything not
      in your bullets, no clichés. Read every sentence.
- [ ] Posting with a clearance/citizenship line shows `DEAL-BREAKERS?`.
- [ ] GAPS lists skills you really lack; PARTIAL notes say why; nothing lacking is shown as covered.
- [ ] Run again: `up to date, reused`, no model calls.
- [ ] `--force` rebuilds files; cached model calls are not repeated.
- [ ] Edit your master (change one bullet): the next run regenerates.

## 4. Rewording (only if you use it)
- [ ] `tailor --rephrase`: every `rephrased` bullet means the same as the original, read side by side.
- [ ] `review` lists rejected rewrites with reasons; the resume kept the originals.
- [ ] `--accept <id>` uses the rewrite and `review` still shows it as ACCEPTED.

## 5. Models
- [ ] `compare --models <small>,<big> --url ...`: same requirement count (or differences are
      understood); note seconds and tokens/second on this machine.
- [ ] On the laptop (CPU only): time `tailor` once and record it; raise `llm.timeout_seconds`
      if it times out.

## 6. Privacy
- [ ] `git status` shows no `resume/`, `output/`, `config.yaml` or cache files.
- [ ] During a run, only `localhost:11434` and the job-board hosts are contacted
      (e.g. watch with `ss -tnp` or a firewall log).
