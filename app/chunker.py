"""Split policy Markdown into section chunks and verify quotes against them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

SECTION_HEADING_RE = re.compile(r"^##\s+(\d+)\.\s*(.+?)\s*$")
DOC_TITLE_RE = re.compile(r"^#\s+(.+?)\s*$")


@dataclass(frozen=True)
class PolicyChunk:
    """One numbered section of a policy, or its metadata header (`section == "header"`)."""

    doc_id: str
    doc_title: str
    section: str
    section_title: str
    text: str

    @property
    def embed_text(self) -> str:
        """Text sent to the embedding model, with title and heading for context."""
        return f"{self.doc_title} — Section {self.section}: {self.section_title}\n{self.text}"

    @property
    def section_text(self) -> str:
        """Original Markdown of the section, used to verify quotes."""
        if self.section == "header":
            return f"# {self.doc_title}\n{self.text}"
        return f"## {self.section}. {self.section_title}\n{self.text}"


def normalize_for_quote_check(text: str) -> str:
    """Drop `**`, `#`, `-` and collapse whitespace, as API_CONTRACT.md specifies."""
    cleaned = text.replace("**", "")
    cleaned = re.sub(r"[#\-]", "", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def quote_exists_in_text(quote: str, source_text: str) -> bool:
    norm_quote = normalize_for_quote_check(quote)
    if not norm_quote:
        return False
    return norm_quote in normalize_for_quote_check(source_text)


def _parse_policy(doc_id: str, content: str) -> list[PolicyChunk]:
    doc_title = doc_id
    seen_title = False
    header_lines: list[str] = []
    section: str | None = None
    section_title = ""
    body_lines: list[str] = []
    chunks: list[PolicyChunk] = []

    def emit(sec: str, title: str, lines: list[str]) -> None:
        body = "\n".join(lines).strip()
        if body:
            chunks.append(PolicyChunk(doc_id, doc_title, sec, title, body))

    for line in content.splitlines():
        title_match = DOC_TITLE_RE.match(line)
        if title_match and section is None:
            doc_title = title_match.group(1).strip()
            seen_title = True
            continue

        sec_match = SECTION_HEADING_RE.match(line)
        if sec_match:
            if section is None:
                emit("header", "Policy metadata", header_lines)
            else:
                emit(section, section_title, body_lines)
            section = sec_match.group(1).strip()
            section_title = sec_match.group(2).strip()
            body_lines = []
        elif section is not None:
            body_lines.append(line)
        elif seen_title and line.strip() and not line.lstrip().startswith(">"):
            header_lines.append(line)

    if section is None:
        emit("header", "Policy metadata", header_lines)
    else:
        emit(section, section_title, body_lines)
    return chunks


def load_policy_chunks(policies_dir: Path) -> tuple[list[PolicyChunk], dict[str, str]]:
    """Return all chunks plus the raw Markdown of each policy keyed by `doc_id`."""
    if not policies_dir.is_dir():
        raise FileNotFoundError(f"Policies directory not found: {policies_dir}")

    chunks: list[PolicyChunk] = []
    raw_docs: dict[str, str] = {}
    for path in sorted(policies_dir.glob("*.md")):
        content = path.read_text(encoding="utf-8")
        raw_docs[path.stem] = content
        chunks.extend(_parse_policy(path.stem, content))
    return chunks, raw_docs
