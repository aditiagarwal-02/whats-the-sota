from __future__ import annotations

from pathlib import Path

import typer

from deep_research_agent.models.state import GraphState
from deep_research_agent.pdf_ingest.pipeline import ingest_pdfs_to_chroma
from deep_research_agent.graph.graph_definition import build_core_graph


app = typer.Typer(help="Deep Research Agent CLI")


@app.command("ingest-pdfs")
def ingest_pdfs(
    pdf_dir: Path = typer.Option(..., exists=True, file_okay=False, dir_okay=True, help="Directory of PDFs"),
    markdown_dir: Path = typer.Option(Path("data/markdown"), help="Output directory for Marker markdown"),
    index_dir: Path = typer.Option(Path("data/index"), help="ChromaDB index directory"),
) -> None:
    """
    Run the PDF → Marker → Markdown → Chroma ingestion pipeline.
    """
    ingest_pdfs_to_chroma(pdf_dir=pdf_dir, markdown_dir=markdown_dir, index_dir=index_dir)
    typer.echo(f"Ingested PDFs from {pdf_dir} into index at {index_dir}")


@app.command("run-review")
def run_review(
    query: str = typer.Option(..., "--query", "-q", help="High-level research question"),
    index_dir: Path = typer.Option(Path("data/index"), help="ChromaDB index directory"),
    output_path: Path = typer.Option(Path("outputs/report.md"), help="Where to save the Markdown report"),
) -> None:
    """
    Run the LangGraph-based literature review workflow and save a Markdown report.
    """
    graph = build_core_graph(index_dir=index_dir)
    compiled = graph.compile()
    state = GraphState(query=query)
    final_state = compiled.invoke(state)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    report = (
        final_state.get("report_markdown")
        if isinstance(final_state, dict)
        else getattr(final_state, "report_markdown", None)
    )
    report = report or "# Literature review\n\nNo report generated."
    output_path.write_text(report, encoding="utf-8")
    typer.echo(f"Saved report to {output_path}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()

