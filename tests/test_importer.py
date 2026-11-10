from __future__ import annotations

from typing import Any

import pytest
import yaml

from resume_tailor.importer import (
    ImportDraftError,
    build_yaml,
    contact_from_text,
    import_resume,
    in_source,
    missing_sections,
    normalize_date,
    slug,
    validation_problem,
)
from resume_tailor.resume_io import parse_resume

SOURCE = """# Jordan Example
Springfield, USA | jordan@example.com | (555) 010-0199 | github.com/jordan-example

## Skills
Languages: Python, SQL, Go
Infrastructure: PostgreSQL, Docker

## Experience
### Software Engineer, Acme Corp (June 2021 - present)
- Built FastAPI microservices handling 2M requests per day on PostgreSQL.
- Led a team of 3 engineers migrating batch jobs to an event-driven pipeline.

### Junior Developer, Initech (2019-07 to 2021-05)
- Maintained "internal" Django tools: used by 40 support staff.

## Education
B.S. Computer Science, State University, 2015 - 2019
"""

DRAFT: dict[str, Any] = {
    "name": "Jordan Example", "location": "Springfield, USA",
    "email": "wrong@nowhere.test", "phone": "000", "links": ["github.com/someone-else"],
    "summary": "",
    "skills": [{"group": "Languages", "items": ["Python", "SQL", "Go", "Haskell"]},
               {"group": "Infrastructure", "items": ["PostgreSQL", "Docker"]}],
    "experience": [
        {"role": "Software Engineer", "company": "Acme Corp", "location": "", "start": "2021-06",
         "end": "present", "bullets": [
             "Built FastAPI microservices handling 2M requests per day on PostgreSQL.",
             "Led a team of 10 engineers migrating batch jobs to an event-driven pipeline."]},
        {"role": "Junior Developer", "company": "Initech", "location": "", "start": "2019-07",
         "end": "2021-05", "bullets": ['Maintained "internal" Django tools: used by 40 support staff.']},
    ],
    "education": [{"school": "State University", "degree": "B.S. Computer Science",
                   "start": "2015", "end": "2019"}],
    "projects": [], "certifications": [],
}  # fmt: skip


class FakeLLM:
    def __init__(self, draft: dict[str, Any]) -> None:
        self.draft = draft
        self.prompts: list[str] = []

    def chat_json(
        self, system: str, user: str, schema: dict[str, Any], *, label: str = ""
    ) -> dict[str, Any]:
        self.prompts.append(user)
        return self.draft


def test_contact_comes_from_regex_not_the_model() -> None:
    c = contact_from_text(SOURCE)
    assert c == {"email": "jordan@example.com", "phone": "(555) 010-0199",
                 "links": ["github.com/jordan-example"]}  # fmt: skip
    text, _ = build_yaml(DRAFT, SOURCE)
    assert "jordan@example.com" in text and "wrong@nowhere" not in text
    assert "someone-else" not in text and "(555) 010-0199" in text


def test_fabricated_content_is_marked_check() -> None:
    text, checks = build_yaml(DRAFT, SOURCE)
    assert "Led a team of 10 engineers" in text
    line = next(ln for ln in text.splitlines() if "team of 10" in ln)
    assert "# CHECK" in line
    assert any("team of 10" in c for c in checks)
    assert any("Haskell" in c for c in checks)  # a skill that is not in the text
    assert "# CHECK: not in your text: Haskell" in text
    # verbatim lines are not marked
    ok = next(ln for ln in text.splitlines() if "2M requests per day" in ln)
    assert "CHECK" not in ok


def test_draft_header_says_it_is_not_truth() -> None:
    text, _ = build_yaml(DRAFT, SOURCE)
    assert text.startswith("# DRAFT") and "NOT truth" in text


def test_output_is_valid_yaml_that_loads_as_a_master_resume() -> None:
    text, _ = build_yaml(DRAFT, SOURCE)
    r = parse_resume(yaml.safe_load(text))
    assert r.contact.name == "Jordan Example" and r.contact.email == "jordan@example.com"
    ids = [b.id for b in r.all_bullets()]
    assert ids == ["acme-corp-1", "acme-corp-2", "initech-1"]
    assert r.bullet("initech-1").text == 'Maintained "internal" Django tools: used by 40 support staff.'  # type: ignore[union-attr]
    assert r.experience[0].end == "present"
    assert validation_problem(text) == ""


def test_tags_are_guessed_from_your_own_skills_only() -> None:
    text, _ = build_yaml(DRAFT, SOURCE)
    r = parse_resume(yaml.safe_load(text))
    assert set(r.bullet("acme-corp-1").tags) >= {"postgresql"}  # type: ignore[union-attr]
    assert "haskell" not in {t for b in r.all_bullets() for t in b.tags}


def test_ids_are_unique_even_for_repeated_companies() -> None:
    d = {**DRAFT, "experience": [DRAFT["experience"][0], DRAFT["experience"][0]]}
    text, _ = build_yaml(d, SOURCE)
    r = parse_resume(yaml.safe_load(text))
    ids = [e.id for e in r.experience]
    assert ids[0] == "acme-corp" and ids[1].startswith("acme-corp-") and ids[0] != ids[1]
    assert len({*ids, *(b.id for b in r.all_bullets())}) == 2 + 4  # nothing collides, ever


def test_bad_dates_are_reported_not_hidden() -> None:
    bad = {**DRAFT, "experience": [{**DRAFT["experience"][0], "start": "Summer 2022"}]}
    text, _ = build_yaml(bad, SOURCE)
    assert "start" in validation_problem(text)


def test_in_source_ignores_markers_quotes_and_spacing() -> None:
    src = "- Built “fast”  services\n  on Linux"
    assert in_source('Built "fast" services on Linux', src)
    assert not in_source("Built slow services", src)
    assert not in_source("", src)


def test_import_resume_end_to_end_and_limits() -> None:
    llm = FakeLLM(DRAFT)
    text, checks, problem = import_resume(SOURCE, llm, max_chars=10_000)
    assert "RESUME TEXT:" in llm.prompts[0] and problem == "" and len(checks) == 2
    with pytest.raises(ImportDraftError, match="heavier"):
        import_resume(SOURCE, llm, max_chars=100)
    with pytest.raises(ImportDraftError, match="empty"):
        import_resume("  \n", llm, max_chars=100)


def test_slug() -> None:
    assert slug("Acme Corp.") == "acme-corp" and slug("???") == "item"


def test_invented_employer_role_or_degree_is_marked_check() -> None:
    bad = {**DRAFT,
           "experience": [{**DRAFT["experience"][0], "company": "Globex Industries",
                           "role": "Chief Architect"}],
           "education": [{"school": "State University", "degree": "Ph.D. Physics"}]}  # fmt: skip
    text, checks = build_yaml(bad, SOURCE)
    marked = {ln.split(":")[0].strip() + ":" + ln.split(":")[1].split("#")[0].strip().strip('"')
              for ln in text.splitlines() if "CHECK: not found verbatim" in ln and "company" in ln
              or "role" in ln and "CHECK" in ln or "degree" in ln and "CHECK" in ln}  # fmt: skip
    assert any("company: Globex Industries" in c for c in checks)
    assert any("role: Chief Architect" in c for c in checks)
    assert any("degree: Ph.D. Physics" in c for c in checks)
    assert not any("school: State University" in c for c in checks)  # real, so unmarked
    assert marked, "the CHECK comments must be on the lines themselves"


def test_blank_placeholder_entries_are_dropped() -> None:
    padded = {**DRAFT,
              "certifications": [{"name": "", "issuer": "", "date": ""}],
              "projects": [{"name": "", "link": "", "bullets": []}],
              "education": [*DRAFT["education"], {"school": "", "degree": ""}],
              "skills": [*DRAFT["skills"], {"group": "Other", "items": []}]}  # fmt: skip
    text, _ = build_yaml(padded, SOURCE)
    r = parse_resume(yaml.safe_load(text))
    assert r.certifications == () and r.projects == () and len(r.education) == 1
    assert [g.group for g in r.skills] == ["Languages", "Infrastructure"]
    assert validation_problem(text) == ""


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Jun 2021", "2021-06"), ("June 2021", "2021-06"), ("sept 2020", "2020-09"),
        ("Dec. 2019", "2019-12"), ("06/2021", "2021-06"), ("6-2021", "2021-06"),
        ("2021", "2021"), ("2021-06", "2021-06"), ("Present", "present"), ("current", "present"),
        ("", ""), ("Summer 2022", "Summer 2022"), ("13/2021", "13/2021"),
    ],
)  # fmt: skip
def test_normalize_date(raw: str, expected: str) -> None:
    assert normalize_date(raw) == expected


def test_verbatim_model_dates_are_normalized_by_code() -> None:
    d = {**DRAFT, "experience": [{**DRAFT["experience"][0], "start": "Jun 2021", "end": "Present"}],
         "education": [{"school": "State University", "degree": "B.S. Computer Science",
                        "start": "Aug 2015", "end": "May 2019"}]}  # fmt: skip
    text, _ = build_yaml(d, SOURCE)
    r = parse_resume(yaml.safe_load(text))
    assert (r.experience[0].start, r.experience[0].end) == ("2021-06", "present")
    assert (r.education[0].start, r.education[0].end) == ("2015-08", "2019-05")


def test_a_dropped_section_is_warned_about() -> None:
    d = {k: v for k, v in DRAFT.items() if k != "education"}
    assert missing_sections(drop := d, SOURCE) == ["education"]
    text, checks = build_yaml(drop, SOURCE)
    assert "# WARNING: your text has a EDUCATION section but nothing was extracted" in text
    assert any("education" in c for c in checks)
    assert missing_sections(DRAFT, SOURCE) == []  # nothing missing when it was extracted
    assert missing_sections({}, "no headings here") == []
    assert missing_sections({}, "**Projects**\n- x") == ["projects"]  # bold headings count too
