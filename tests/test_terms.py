from __future__ import annotations

import pytest

from resume_tailor.terms import AliasIndex, build_index, contains, norm


@pytest.mark.parametrize(
    ("text", "term", "expected"),
    [
        ("Built apps in JavaScript", "Java", False),
        ("Wrote Java services", "Java", True),
        ("Java.", "Java", True),
        ("Systems in C++ and Rust", "C", False),
        ("Systems in C and Rust", "C", True),
        ("Systems in C++", "C++", True),
        ("Wrote a Go CLI", "Go", True),
        ("Ready to go to market, go-to-market plans", "Go", False),
        ("let's go build", "Go", False),  # lowercase word, not the language
        ("Golang services", "Golang", True),
        ("Used Node.js daily", "Node.js", True),
        ("Used Node.js daily", "Node", False),  # 'node' inside 'node.js' is not bare Node
        ("Built on ASP.NET Core", ".NET", False),
        ("Ran on .NET 8", ".NET", True),
        ("PostgreSQL 15", "postgresql", True),
        ("React-based UI", "React", False),  # hyphen-joined compound: be conservative
        ("R and Python", "R", True),
        ("Our R&D team", "R", False),
        ("", "Python", False),
        ("anything", "  ", False),
    ],
)
def test_contains_boundaries(text: str, term: str, expected: bool) -> None:
    assert contains(text, term) is expected


def test_same_forms_include_builtins() -> None:
    idx = AliasIndex()
    forms = {norm(f) for f in idx.same_forms("Postgres")}
    assert {"postgres", "postgresql", "psql"} <= forms
    assert idx.same_forms("Rust") == ["Rust"]  # unknown term: just itself


def test_same_forms_start_with_the_asked_term() -> None:
    assert AliasIndex().same_forms("k8s")[0] == "k8s"


def test_related_never_leaks_into_same() -> None:
    idx = AliasIndex()
    assert "GitHub Actions" in idx.related_forms("CI/CD")
    assert "GitHub Actions" not in idx.same_forms("CI/CD")
    assert "SQL" not in [f for f in idx.same_forms("PostgreSQL")]


def test_resume_aliases_extend_builtins() -> None:
    idx = build_index([("same", ("Pg", "PostgreSQL")), ("related", ("event-driven", "pipelines"))])
    assert "Pg" in idx.same_forms("Postgres")  # merged into the built-in group
    assert "pipelines" in idx.related_forms("event-driven")


def test_related_is_symmetric_and_excludes_self() -> None:
    idx = AliasIndex()
    rel = idx.related_forms("Docker")
    assert "Kubernetes" in rel and "Docker" not in rel
