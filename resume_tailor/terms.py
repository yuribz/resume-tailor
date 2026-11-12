"""Term normalization, alias groups and boundary-safe matching. Pure.

Why not substring search: `Java` must not match inside `JavaScript`, `C` must not match `C++`,
and the common word "go" must not count as the language Go.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

# Terms that are ordinary words/letters: matched case-sensitively as written here.
_AMBIGUOUS = {
    "go": "Go", "r": "R", "c": "C", "rest": "REST", "ml": "ML", "js": "JS", "ts": "TS",
    "node": "Node", "react": "React", "swift": "Swift", "spark": "Spark",
}  # fmt: skip

# Spelling variants of the same thing; the first entry is the canonical form.
BUILTIN_SAME: tuple[tuple[str, ...], ...] = (
    ("PostgreSQL", "Postgres", "psql"),
    ("Kubernetes", "k8s"),
    ("JavaScript", "JS"),
    ("TypeScript", "TS"),
    ("Go", "Golang"),
    ("C++", "cpp"),
    ("Node.js", "NodeJS", "Node"),
    ("React", "React.js", "ReactJS"),
    ("Vue", "Vue.js"),
    ("AWS", "Amazon Web Services"),
    ("GCP", "Google Cloud", "Google Cloud Platform"),
    ("Azure", "Microsoft Azure"),
    ("MongoDB", "Mongo"),
    ("Elasticsearch", "Elastic Search"),
    ("CI/CD", "CICD", "continuous integration"),
    ("REST", "RESTful", "REST API", "REST APIs"),
    ("ML", "machine learning"),
    ("LLM", "LLMs", "large language models"),
    ("scikit-learn", "sklearn"),
    ("OOP", "object-oriented programming", "object oriented programming"),
)

# Overlapping, not identical: a hit here is only ever a *partial* match.
BUILTIN_RELATED: tuple[tuple[str, ...], ...] = (
    ("CI/CD", "GitHub Actions", "Jenkins", "GitLab CI"),
    ("SQL", "PostgreSQL", "MySQL", "SQLite"),
    ("containers", "Docker", "Kubernetes"),
    ("cloud", "AWS", "GCP", "Azure"),
)


def norm(term: str) -> str:
    return re.sub(r"\s+", " ", term.strip()).casefold()


@lru_cache(maxsize=4096)
def _pattern(form: str) -> re.Pattern[str]:
    key = norm(form)
    if key in _AMBIGUOUS:
        body, flags = re.escape(_AMBIGUOUS[key]), 0
    else:
        body, flags = re.escape(form.strip()), re.IGNORECASE
    # not glued to other word chars, and not "node" inside "node.js" / "-"-joined compounds
    return re.compile(rf"(?<![\w+#&-]){body}(?![\w+#&-]|\.\w)", flags)


def contains(text: str, form: str) -> bool:
    """Does `text` mention `form` as a standalone term?"""
    return bool(form.strip()) and _pattern(form).search(text) is not None


class AliasIndex:
    """Resolves a term to its same-meaning forms and to merely related forms."""

    def __init__(
        self,
        same: Iterable[Iterable[str]] = BUILTIN_SAME,
        related: Iterable[Iterable[str]] = BUILTIN_RELATED,
    ) -> None:
        parent: dict[str, str] = {}

        def find(x: str) -> str:
            while parent.setdefault(x, x) != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        self._display: dict[str, str] = {}
        for group in same:
            forms = [t for t in group if t.strip()]
            for t in forms:
                self._display.setdefault(norm(t), t.strip())
            for t in forms[1:]:
                parent[find(norm(t))] = find(norm(forms[0]))
        self._find = find
        self._members: dict[str, list[str]] = {}
        for k in list(parent):
            self._members.setdefault(find(k), []).append(k)
        self._related = []
        for g in related:
            names = [t for t in g if t.strip()]
            for t in names:
                self._display.setdefault(norm(t), t.strip())
            self._related.append([norm(t) for t in names])

    def same_forms(self, term: str) -> list[str]:
        """The term itself first, then every alias that means the same thing."""
        k = norm(term)
        root = self._find(k)
        others = [m for m in self._members.get(root, []) if m != k]
        return [term.strip(), *(self._display.get(m, m) for m in sorted(others))]

    def related_forms(self, term: str) -> list[str]:
        same = {norm(f) for f in self.same_forms(term)}
        out: list[str] = []
        for g in self._related:
            if any(self._find(m) in {self._find(s) for s in same} for m in g):
                for m in g:
                    if self._find(m) not in {self._find(s) for s in same} and m not in out:
                        out.append(m)
        return [self._display.get(m, m) for m in out]


def build_index(resume_aliases: Iterable[tuple[str, tuple[str, ...]]] = ()) -> AliasIndex:
    """Built-ins plus the user's `aliases:` groups (kind, terms)."""
    same = [*BUILTIN_SAME]
    related = [*BUILTIN_RELATED]
    for kind, terms in resume_aliases:
        (same if kind == "same" else related).append(terms)
    return AliasIndex(same, related)


_IRREGULAR = {"led": "lead", "built": "build", "ran": "run", "wrote": "write", "written": "write",
              "drove": "drive", "driven": "drive", "managed": "manag"}  # fmt: skip


def stem(word: str) -> str:
    """Crude suffix stripping for comparing word families. Never used to *claim* a match."""
    w = word.lower()
    w = _IRREGULAR.get(w, w)
    if w.endswith("ies") and len(w) > 4:
        return w[:-3] + "y"  # queries -> query
    for suffix in ("ing", "ed", "es", "s"):
        if w.endswith(suffix) and len(w) - len(suffix) >= 3:
            w = w[: -len(suffix)]
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w
