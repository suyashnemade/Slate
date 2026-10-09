# Slate — Multimodal Agentic Document Intelligence

Slate is a production-grade, multimodal **LangChain & LangGraph** agentic retrieval and reasoning engine. It parses, indexes, queries, and reasons across complex documents (PDFs, Markdown, relational Tables, Diagrams, and Figures) with verified provenance citations and transparent scratchpad observability.

---

## Key Highlights

- **Hybrid Router-ReAct State Machine**: Dual-track LangGraph architecture:
  - **Fast Path (< 2s)**: Simple factual lookups bypass multi-turn overhead through a direct, single-pass dense retrieval and cross-encoder pipeline.
  - **Bounded ReAct Agent Loop**: Complex, multi-hop, comparative, or quantitative queries activate an autonomous tool-calling loop bounded by a hard guardrail (`max_iterations = 3`).
- **Real Typed Tools**:
  - `search_text_chunks`: Dense ChromaDB search re-scored with the local BGE Cross-Encoder (`BAAI/bge-reranker-v2-m3`).
  - `query_table_sql`: Safe, read-only SQL execution against structured tabular data in SQLite `TableStore`.
  - `search_figures`: Visual metadata, image caption, and CLIP embedding similarity search against `ImageStore`.
- **Zero Silent Fallbacks**: Swallowing `except Exception: pass` blocks are eliminated in favor of structured logging and observable `warnings` and `degraded_state` tracking.
- **Multimodal Multi-Store Indexing**: Layout-aware document parsing via **Docling**, scanned fallback via **PaddleOCR**, vector indexing in **ChromaDB**, tabular storage in **TableStore** (SQLite), and visual figures in **ImageStore**.
- **Transparent Scratchpad Observability**: Agent thought processes, tool invocations, and observations are exposed via FastAPI and rendered in a collapsible, interactive accordion in the React UI.
- **Audited Provenance & Verification**: Built-in LLM-as-judge answer verification and inline bracket citations (`[filename.pdf, p.X]`) linked to verified document passages.
- **Quantitative RAGAS Benchmarking**: Built-in evaluation harness measuring **Faithfulness**, **Answer Relevancy**, **Context Precision**, and **Context Recall**.

---

## Architecture Overview

### Ingestion Pipeline
![Ingestion Pipeline](DOCUMENTATION/images/ingestion-flow.png)

### Hybrid Query Pipeline
![Hybrid Query Pipeline](DOCUMENTATION/images/query-flow.png)

<!-- ---

## Evaluation Benchmark

Slate includes a local evaluation harness implementing the 4 core RAGAS metrics without external cloud dependencies:

| Metric | Definition | Implementation |
|---|---|---|
| **Faithfulness** | Ratio of claims in the generated answer supported by context | Lexical claim extraction vs. source context token overlap |
| **Answer Relevancy** | How directly the answer addresses the question | Query intent token coverage with evasion penalties |
| **Context Precision** | Signal-to-noise ratio and rank of relevant retrieved passages | Mean Average Precision at $k$ across retrieved passages |
| **Context Recall** | Extent to which ground truth information was retrieved | Ground truth token recall across aggregated context |

Run the evaluation engine against custom or benchmark datasets:
```bash
python evaluate.py --dataset data/evaluation_dataset.json --output data/evaluation_report.json
```

--- -->

## Quickstart

### 1. Installation
Ensure Python 3.13+ and Node.js 18+ are installed:
```bash
git clone <repo_url>
cd Slate

# Setup Python environment
uv sync  # or python -m venv .venv && .venv/Scripts/pip install -e .
```

### 2. Configure Environment
Create `.env` from `.env.example`:
```bash
cp .env.example .env
```
Configure your preferred LLM provider (`GROQ_API_KEY`, `GEMINI_API_KEY`, or `OPENAI_API_KEY`). Slate gracefully falls back to deterministic local processing when API keys are not supplied.

### 3. Run Backend API
```bash
python main.py
# Server runs on http://127.0.0.1:8000
```
Interactive OpenAPI documentation is available at `http://127.0.0.1:8000/docs`.

### 4. Run Frontend UI
```bash
cd ui/new_frontend
npm install
npm run dev
# Frontend runs on http://localhost:5173
```

