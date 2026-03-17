# What's the SoTA?

Hi, thanks for visiting my slice of the internet. This is a hobby project I made over 2 weeks trying to build a workflow for an autonomous deep research agents. This basically ingests your PDF papers, runs a multi-agent literature review, and produces summary and a structured research gap report. I run this locally on Ollama on a Llama v3 model on a Macbook M5 Air, with 16 GB RAM using MPS. Next order of business for me is to figure out how I can optimize this to improve retrieval on PDFs, improve long context memory and make things faster all the while running on my local system.

Call me cheap but also efficient. Might spend a few bucks trying to run this on hosted GPUs and gauge the performance gap:)

Claude helped me build amazing albeit unasthetic mermaid visuals that hopefully will give you a better idea of what this is. Might spend a weekend creating a more aesthetic diagram. Keep checking this out.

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

### Here's an impressive mermaid diagram Claude built based on my code. I think this puts things across pretty neatly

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

## Problems

Pretty slow right now, across 15 PDFs I downloaded on test time scaling for videos, it takes close to 5.9 minutes.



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

**Best part, completely local, use Ollama and Mac's MPS:**

```bash
ollama pull llama3
python -m deep_research_agent.cli run-review \
  --query "What's the SoTA on test-time training for video understanding and where are the gaps?" \
  --index-dir data/index \
  --output-path outputs/report.md
```

Reports are written to `outputs/report.md` (and can be extended to JSON).

---

## Requirements

Specifically configured it to run on Apple MPS, no GPU needed:)


---

## License

MIT. See [LICENSE](LICENSE).
