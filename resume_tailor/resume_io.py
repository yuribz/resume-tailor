"""Master resume: structured YAML -> validated dataclasses. Pure apart from `load_resume`."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


class ResumeError(ValueError):
    """The master resume is malformed; the message names the offending path."""


_DATE = re.compile(r"^\d{4}(-(0[1-9]|1[0-2]))?$")
_ID = re.compile(r"^[a-z0-9][a-z0-9_-]*$")


@dataclass(frozen=True)
class Bullet:
    id: str
    text: str
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class Contact:
    name: str
    location: str = ""
    email: str = ""
    phone: str = ""
    links: tuple[str, ...] = ()


@dataclass(frozen=True)
class SkillGroup:
    group: str
    items: tuple[str, ...]


@dataclass(frozen=True)
class Experience:
    id: str
    role: str
    company: str
    start: str
    end: str  # YYYY[-MM] or "present"
    location: str = ""
    bullets: tuple[Bullet, ...] = ()


@dataclass(frozen=True)
class Education:
    id: str
    school: str
    degree: str
    start: str = ""
    end: str = ""
    details: tuple[Bullet, ...] = ()


@dataclass(frozen=True)
class Project:
    id: str
    name: str
    link: str = ""
    bullets: tuple[Bullet, ...] = ()


@dataclass(frozen=True)
class Certification:
    id: str
    name: str
    issuer: str = ""
    date: str = ""


@dataclass(frozen=True)
class AliasGroup:
    """Terms that mean the same thing (`same`) or that merely overlap (`related`)."""

    kind: str  # "same" | "related"
    terms: tuple[str, ...]


@dataclass(frozen=True)
class Resume:
    contact: Contact
    summary: str = ""
    skills: tuple[SkillGroup, ...] = ()
    experience: tuple[Experience, ...] = ()
    education: tuple[Education, ...] = ()
    projects: tuple[Project, ...] = ()
    certifications: tuple[Certification, ...] = ()
    aliases: tuple[AliasGroup, ...] = ()
    _bullets: dict[str, Bullet] = field(default_factory=dict, compare=False, repr=False)

    def bullet(self, bullet_id: str) -> Bullet | None:
        return self._bullets.get(bullet_id)

    def all_bullets(self) -> list[Bullet]:
        return list(self._bullets.values())


def _map(v: Any, path: str) -> dict[str, Any]:
    if not isinstance(v, dict):
        raise ResumeError(f"{path}: expected a mapping")
    return v


def _list(v: Any, path: str) -> list[Any]:
    if v is None:
        return []
    if not isinstance(v, list):
        raise ResumeError(f"{path}: expected a list")
    return v


def _str(d: dict[str, Any], key: str, path: str, *, required: bool = False) -> str:
    v = d.get(key)
    if v is None or v == "":
        if required:
            raise ResumeError(f"{path}.{key}: required")
        return ""
    if not isinstance(v, (str, int)):
        raise ResumeError(f"{path}.{key}: expected text")
    return str(v).strip()


def _date(d: dict[str, Any], key: str, path: str, *, allow_present: bool = False) -> str:
    v = _str(d, key, path)
    if allow_present and v.lower() == "present":
        return "present"
    if v and not _DATE.match(v):
        raise ResumeError(f"{path}.{key}: expected YYYY or YYYY-MM, got {v!r}")
    return v


def _check_id(value: str, path: str, seen: set[str]) -> str:
    if not _ID.match(value):
        raise ResumeError(f"{path}.id: {value!r} must be lowercase letters/digits/-/_")
    if value in seen:
        raise ResumeError(f"{path}.id: duplicate id {value!r}")
    seen.add(value)
    return value


def _bullets(raw: Any, path: str, seen: set[str], index: dict[str, Bullet]) -> tuple[Bullet, ...]:
    out = []
    for i, b in enumerate(_list(raw, path)):
        p = f"{path}[{i}]"
        m = _map(b, p)
        bid = _check_id(_str(m, "id", p, required=True), p, seen)
        tags = tuple(str(t).strip() for t in _list(m.get("tags"), f"{p}.tags"))
        bullet = Bullet(bid, _str(m, "text", p, required=True), tags)
        index[bid] = bullet
        out.append(bullet)
    return tuple(out)


def _aliases(raw: Any) -> tuple[AliasGroup, ...]:
    out = []
    for i, item in enumerate(_list(raw, "aliases")):
        p = f"aliases[{i}]"
        if isinstance(item, list):
            kind, terms = "same", item
        elif isinstance(item, dict) and len(item) == 1 and next(iter(item)) in ("same", "related"):
            kind, terms = next(iter(item)), next(iter(item.values()))
        else:
            raise ResumeError(f"{p}: expected a list of terms, or {{same|related: [terms]}}")
        names = tuple(str(t).strip() for t in _list(terms, p))
        if len(names) < 2 or not all(names):
            raise ResumeError(f"{p}: needs at least two non-empty terms")
        out.append(AliasGroup(kind, names))
    return tuple(out)


def parse_resume(raw: Any) -> Resume:
    """Validate an already-parsed YAML document. Ids are unique across the whole resume."""
    root = _map(raw, "resume")
    seen: set[str] = set()
    index: dict[str, Bullet] = {}

    c = _map(root.get("contact"), "contact")
    contact = Contact(
        name=_str(c, "name", "contact", required=True),
        location=_str(c, "location", "contact"),
        email=_str(c, "email", "contact"),
        phone=_str(c, "phone", "contact"),
        links=tuple(str(x) for x in _list(c.get("links"), "contact.links")),
    )

    skills = []
    for i, g in enumerate(_list(root.get("skills"), "skills")):
        p = f"skills[{i}]"
        m = _map(g, p)
        items = tuple(str(x).strip() for x in _list(m.get("items"), f"{p}.items"))
        skills.append(SkillGroup(_str(m, "group", p, required=True), items))

    experience = []
    for i, e in enumerate(_list(root.get("experience"), "experience")):
        p = f"experience[{i}]"
        m = _map(e, p)
        eid = _check_id(_str(m, "id", p, required=True), p, seen)
        start = _date(m, "start", p)
        if not start:
            raise ResumeError(f"{p}.start: required")
        end = _date(m, "end", p, allow_present=True)
        if not end:
            raise ResumeError(f"{p}.end: required (use 'present' if current)")
        experience.append(
            Experience(
                id=eid,
                role=_str(m, "role", p, required=True),
                company=_str(m, "company", p, required=True),
                start=start,
                end=end,
                location=_str(m, "location", p),
                bullets=_bullets(m.get("bullets"), f"{p}.bullets", seen, index),
            )
        )

    education = []
    for i, e in enumerate(_list(root.get("education"), "education")):
        p = f"education[{i}]"
        m = _map(e, p)
        education.append(
            Education(
                id=_check_id(_str(m, "id", p, required=True), p, seen),
                school=_str(m, "school", p, required=True),
                degree=_str(m, "degree", p, required=True),
                start=_date(m, "start", p),
                end=_date(m, "end", p, allow_present=True),
                details=_bullets(m.get("details"), f"{p}.details", seen, index),
            )
        )

    projects = []
    for i, e in enumerate(_list(root.get("projects"), "projects")):
        p = f"projects[{i}]"
        m = _map(e, p)
        projects.append(
            Project(
                id=_check_id(_str(m, "id", p, required=True), p, seen),
                name=_str(m, "name", p, required=True),
                link=_str(m, "link", p),
                bullets=_bullets(m.get("bullets"), f"{p}.bullets", seen, index),
            )
        )

    certs = []
    for i, e in enumerate(_list(root.get("certifications"), "certifications")):
        p = f"certifications[{i}]"
        m = _map(e, p)
        certs.append(
            Certification(
                id=_check_id(_str(m, "id", p, required=True), p, seen),
                name=_str(m, "name", p, required=True),
                issuer=_str(m, "issuer", p),
                date=_date(m, "date", p),
            )
        )

    return Resume(
        contact=contact,
        summary=_str(root, "summary", "resume"),
        skills=tuple(skills),
        experience=tuple(experience),
        education=tuple(education),
        projects=tuple(projects),
        certifications=tuple(certs),
        aliases=_aliases(root.get("aliases")),
        _bullets=index,
    )


class _StrictLoader(yaml.SafeLoader):
    """SafeLoader that refuses duplicate keys. Plain YAML keeps the last one and silently drops
    the rest, which would delete whole sections (e.g. a second `projects:`) from your resume."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Any, Any]:
        seen: set[Any] = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    None, None, f"duplicate key {key!r}: merge the two sections into one",
                    key_node.start_mark,
                )
            seen.add(key)
        return super().construct_mapping(node, deep)


def load_resume(path: Path) -> Resume:
    try:
        raw = yaml.load(path.read_text(encoding="utf-8"), Loader=_StrictLoader)  # noqa: S506
    except OSError as e:
        raise ResumeError(f"cannot read {path}: {e}") from e
    except yaml.YAMLError as e:
        raise ResumeError(f"{path}: invalid YAML: {e}") from e
    return parse_resume(raw)
