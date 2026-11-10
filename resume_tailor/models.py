"""Core data types shared across the pipeline."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class Posting:
    """One job posting, normalized. Nothing downstream knows where it came from."""

    company: str
    title: str
    description: str  # plain text
    url: str = ""
    source: str = ""  # greenhouse | lever | ashby | jobpoller:<ats> | file
    location: str = ""
    ref: str = ""  # id within its source (ATS job id, jobpoller id, ...)

    def content_hash(self) -> str:
        """Stable hash of what the pipeline actually reads (cache key component)."""
        h = hashlib.sha256()
        for part in (self.company, self.title, self.description):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        return h.hexdigest()[:16]


@dataclass(frozen=True)
class Requirement:
    id: str  # r1, r2, ... stable within one analysis
    text: str
    quote: str  # verbatim from the posting (checked)
    level: str  # must | nice
    category: str  # skill | experience | education | clearance | citizenship | other
    terms: tuple[str, ...] = ()  # one skill and its spellings; empty for non-skill requirements
    years: int = 0  # explicitly stated years of experience, else 0


@dataclass(frozen=True)
class Analysis:
    seniority: str
    responsibilities: tuple[str, ...]
    keywords: tuple[str, ...]
    requirements: tuple[Requirement, ...]
    deal_breakers: tuple[str, ...] = ()  # sentences from the posting, regex-detected
    dropped: tuple[str, ...] = ()  # model claims discarded because the quote isn't in the posting
