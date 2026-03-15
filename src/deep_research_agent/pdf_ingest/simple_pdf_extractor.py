from __future__ import annotations

from pathlib import Path
from typing import Iterable, List

from pypdf import PdfReader


def extract_text_from_pdf(pdf_path: Path) -> str:
    reader = PdfReader(str(pdf_path))
    texts: List[str] = []
    for page in reader.pages:
        try:
            texts.append(page.extract_text() or "")
        except Exception:
            continue
    return "\n\n".join(texts)


def batch_extract_text(pdf_dir: Path, markdown_dir: Path) -> Iterable[Path]:
    """
    Simple fallback: convert each PDF in pdf_dir to a single markdown-like .md file
    using plain extracted text (no high-fidelity layout).
    """
    pdf_dir = pdf_dir.expanduser().resolve()
    markdown_dir = markdown_dir.expanduser().resolve()
    markdown_dir.mkdir(parents=True, exist_ok=True)

    for pdf_path in pdf_dir.glob("*.pdf"):
        text = extract_text_from_pdf(pdf_path)
        md_path = markdown_dir / f"{pdf_path.stem}.md"
        md_path.write_text(text, encoding="utf-8")
        yield md_path

