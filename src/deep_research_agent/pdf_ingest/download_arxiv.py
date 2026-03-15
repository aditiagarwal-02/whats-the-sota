import arxiv
from pathlib import Path

def download_arxiv_pdfs(
    query: str,
    max_papers: int = 15,
    out_dir: str = "data/pdfs",
):
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    search = arxiv.Search(
        query=query,
        max_results=max_papers,
        sort_by=arxiv.SortCriterion.SubmittedDate,
        sort_order=arxiv.SortOrder.Descending,
    )

    for i, result in enumerate(search.results(), start=1):
        # Create a nice filename: YEAR_ID_TITLE.pdf (sanitized)
        year = result.published.year
        arxiv_id = result.get_short_id()
        title_sanitized = "".join(
            c if c.isalnum() or c in (" ", "_", "-") else "_"
            for c in result.title
        ).strip().replace(" ", "_")

        filename = f"{year}_{arxiv_id}_{title_sanitized}.pdf"
        pdf_path = out_path / filename

        print(f"[{i}/{max_papers}] Downloading {arxiv_id} -> {pdf_path}")
        result.download_pdf(filename=str(pdf_path))

    print(f"Done. PDFs saved to: {out_path.resolve()}")

if __name__ == "__main__":
    # Change the query to your topic, e.g.:
    # "large language models", "self-supervised learning", etc.
    download_arxiv_pdfs(query="large language models", max_papers=15)