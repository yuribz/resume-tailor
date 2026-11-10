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
