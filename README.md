# What's the SoTA?

**Autonomous deep research agent** that ingests your PDF papers, runs a multi-agent literature review, and produces **state-of-the-art summaries + research gap reports**—with optional self-correction over conflicting citations.

---

## What it does

```mermaid
flowchart LR
  subgraph input [Your input]
    PDFs[PDF papers]
    Query[Research question]
  end
  subgraph pipeline [Pipeline]
    Ingest[Ingest & index]
    Graph[Multi-agent graph]
    Report[SoTA + gaps report]
  end
  PDFs --> Ingest
  Ingest --> Graph
  Query --> Graph
  Graph --> Report
```

You drop PDFs in a folder, ask a question like *"What's the SoTA on test-time training for video understanding and where are the gaps?"*, and get a structured Markdown report: problem scope, methods taxonomy, key findings, conflicts, and concrete research gaps.

---

## Architecture

### High-level

```mermaid
flowchart TB
  subgraph data [Data layer]
    PDF[Local PDFs]
    MD[Markdown / chunks]
    Chroma[ChromaDB index]
  end
  subgraph agents [LangGraph agents]
    P[Planner]
    R[Retriever]
    A[Analyst]
    CC[Cross-checker]
    GF[Gap finder]
    S[Synthesizer]
    C[Critic]
  end
  PDF --> MD
  MD --> Chroma
  P --> R
  R --> A
  A --> CC
  CC --> GF
  GF --> S
  S --> C
  Chroma <--> R
  C -.->|needs_research| R
```

- **Data layer:** PDFs → (optional Marker or built-in pypdf) → cleaned Markdown → chunking → **ChromaDB** for semantic search.
- **Agents:** Planner decomposes the question; Retriever fetches relevant chunks; Analyst summarizes papers; Cross-checker finds conflicts; Gap finder proposes gaps; Synthesizer writes the report; Critic can trigger another retrieval round.

### Multi-agent flow (detail)

```mermaid
sequenceDiagram
  participant User
  participant Planner
  participant Retriever
  participant Analyst
  participant CrossChecker
  participant GapFinder
  participant Synthesizer
  participant Critic

  User->>Planner: Research question
  Planner->>Planner: Sub-tasks
  Planner->>Retriever: Sub-queries
  Retriever->>ChromaDB: similarity_search
  ChromaDB->>Retriever: Chunks
  Retriever->>Analyst: Chunks
  Analyst->>Analyst: Per-paper summaries
  Analyst->>CrossChecker: Summaries
  CrossChecker->>CrossChecker: Conflicts + follow-ups
  CrossChecker->>GapFinder: Conflicts
  GapFinder->>GapFinder: Research gaps
  GapFinder->>Synthesizer: Gaps + summaries
  Synthesizer->>Synthesizer: Draft report
  Synthesizer->>Critic: Report
  Critic->>User: Final report (or loop back to Retriever)
```

---

## Features

| Feature | Description |
|--------|-------------|
| **PDF → index** | Ingest 1000+ papers: pypdf-based extraction (no Marker required), optional Marker for higher fidelity. |
| **Semantic search** | ChromaDB + SentenceTransformer embeddings; filter by metadata later if needed. |
| **Multi-agent review** | LangGraph: Planner → Retriever → Analyst → Cross-checker → Gap finder → Synthesizer → Critic. |
| **Self-correction** | Critic can request more evidence; follow-up queries re-run retrieval and append to state. |
| **Local or API LLM** | Default: **Ollama** (e.g. `llama3`). Override with `LLM_MODEL` / `LLM_BASE_URL` for DeepSeek, OpenAI, etc. |
| **CLI** | `ingest-pdfs` and `run-review`; report written to Markdown (and optionally JSON). |

---

## Project layout

```
dwiti/
├── src/deep_research_agent/
│   ├── config.py          # LLM and embedding config (env-based)
│   ├── cli.py             # Typer CLI: ingest-pdfs, run-review
│   ├── models/            # Pydantic: document, state, report
│   ├── pdf_ingest/        # PDF → Markdown → chunks (pypdf or Marker)
│   ├── vectorstore/       # ChromaDB wrapper
│   ├── agents/            # Planner, Retriever, Analyst, CrossChecker, GapFinder, Synthesizer, Critic
│   └── graph/             # LangGraph definition
├── pyproject.toml
├── README.md
└── .gitignore
```

---

## Getting started

### 1. Clone and install

```bash
git clone https://github.com/YOUR_USERNAME/whats-the-sota.git   # replace with your repo URL
cd whats-the-sota
python3 -m venv .venv
source .venv/bin/activate   # or: .venv\Scripts\activate on Windows
pip install -e '.[dev]'
```

### 2. (Optional) Download sample PDFs from arXiv

```bash
python -m deep_research_agent.pdf_ingest.download_arxiv
# Edit query/count in the script if you like; PDFs go to data/pdfs/
```

### 3. Ingest PDFs into the index

```bash
mkdir -p data/pdfs data/markdown data/index
# Put your PDFs in data/pdfs, then:
python -m deep_research_agent.cli ingest-pdfs \
  --pdf-dir data/pdfs \
  --markdown-dir data/markdown \
  --index-dir data/index
```

### 4. Run a literature review

**Using Ollama (default, no API key):**

```bash
ollama pull llama3
python -m deep_research_agent.cli run-review \
  --query "What's the SoTA on test-time training for video understanding and where are the gaps?" \
  --index-dir data/index \
  --output-path outputs/report.md
```

**Using an API (e.g. DeepSeek / OpenAI):**

```bash
export LLM_MODEL=deepseek-reasoner
export LLM_BASE_URL=https://api.deepseek.com/v1
export LLM_API_KEY=sk-...
python -m deep_research_agent.cli run-review --query "..." --index-dir data/index --output-path outputs/report.md
```

Reports are written to `outputs/report.md` (and can be extended to JSON).

---

## Example output (excerpt)

The synthesizer produces a structured report, for example:

- **Problem definition & scope**  
- **Methods / taxonomy** (e.g. test-time training, video transformers, benchmarks)  
- **Key findings** (per-paper summaries and metrics where available)  
- **Conflicts & limitations** (e.g. differing setups, missing comparisons)  
- **Research gaps** (concrete open questions and suggested experiments)

---

## Requirements

- **Python** 3.9+
- **Ollama** (optional but recommended for local runs); or any OpenAI-compatible API for the LLM
- No GPU required for the default pypdf + ChromaDB + SentenceTransformer pipeline; GPU can help for large ingestion or optional Marker

---

## Pushing to GitHub

If you created this repo locally and want to publish it as **whats-the-sota**:

1. On GitHub: **New repository** → name: `whats-the-sota` → Create (no README/license).
2. Locally:

```bash
cd /path/to/dwiti
git remote add origin https://github.com/YOUR_USERNAME/whats-the-sota.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username.

---

## License

MIT. See [LICENSE](LICENSE).
