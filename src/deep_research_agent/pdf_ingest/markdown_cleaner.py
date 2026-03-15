from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List


SECTION_HEADERS = [
    "abstract",
    "introduction",
    "background",
    "related work",
    "methods",
    "methodology",
    "experiments",
    "results",
    "discussion",
    "conclusion",
    "limitations",
    "future work",
]


def load_markdown(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def remove_boilerplate(text: str) -> str:
    # Drop common page headers/footers and page numbers
    lines = text.splitlines()
    cleaned: List[str] = []
    for line in lines:
        stripped = line.strip()
        if re.fullmatch(r"\d+", stripped):
            continue
        cleaned.append(line)
    return "\n".join(cleaned)


def normalize_sections(text: str) -> Dict[str, str]:
    """
    Naive heuristic splitter into named sections based on markdown headings.
    Returns mapping {section_name: text}.
    """
    heading_pattern = re.compile(r"^(#+)\\s+(.*)$")
    sections: Dict[str, List[str]] = {}
    current_key = "unknown"
    sections[current_key] = []

    for line in text.splitlines():
        m = heading_pattern.match(line)
        if m:
            title = m.group(2).strip().lower()
            normalized = next((h for h in SECTION_HEADERS if h in title), title)
            current_key = normalized
            sections.setdefault(current_key, [])
        else:
            sections[current_key].append(line)

    return {k: "\n".join(v).strip() for k, v in sections.items() if v}


def clean_markdown_file(path: Path) -> Dict[str, str]:
    raw = load_markdown(path)
    no_boiler = remove_boilerplate(raw)
    return normalize_sections(no_boiler)

