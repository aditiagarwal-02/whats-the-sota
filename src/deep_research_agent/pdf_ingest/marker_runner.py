from __future__ import annotations

import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional


@dataclass
class MarkerResult:
    pdf_path: Path
    markdown_path: Path
    metadata_path: Optional[Path]


def run_marker_on_pdf(
    pdf_path: Path,
    output_dir: Path,
    marker_cli: str = "marker",
) -> MarkerResult:
    """
    Run Marker on a single PDF and store Markdown (and JSON metadata if available).
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    base_name = pdf_path.stem
    md_out = output_dir / f"{base_name}.md"
    json_out = output_dir / f"{base_name}.json"

    cmd = [
        marker_cli,
        "convert",
        str(pdf_path),
        "--output-markdown",
        str(md_out),
        "--output-json",
        str(json_out),
    ]
    subprocess.run(cmd, check=True)

    metadata_path = json_out if json_out.exists() else None
    return MarkerResult(pdf_path=pdf_path, markdown_path=md_out, metadata_path=metadata_path)


def extract_metadata_from_json(json_path: Path) -> dict:
    if not json_path.exists():
        return {}
    with json_path.open("r", encoding="utf-8") as f:
        try:
            data = json.load(f)
        except json.JSONDecodeError:
            return {}
    return data or {}


def batch_run_marker(
    pdf_dir: Path,
    output_dir: Path,
    marker_cli: str = "marker",
) -> List[MarkerResult]:
    pdf_dir = pdf_dir.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    pdfs: Iterable[Path] = pdf_dir.glob("*.pdf")
    results: List[MarkerResult] = []
    for pdf_path in pdfs:
        res = run_marker_on_pdf(pdf_path, output_dir=output_dir, marker_cli=marker_cli)
        results.append(res)
    return results

