# Documentation

Official project documentation for **Slate** — Multimodal Agentic Document Intelligence.

## Contents

| Path | Description |
|---|---|
| [`images/ingestion-flow.png`](images/ingestion-flow.png) | Architecture diagram of the multimodal ingestion pipeline (Docling parsing, OCR fallback, ChromaDB / TableStore / ImageStore indexing). |
| [`images/query-flow.png`](images/query-flow.png) | Architecture diagram of the hybrid query pipeline (Router-ReAct state machine, fast path vs. bounded agent loop). |

## Project Overview

Slate is a production-grade, multimodal **LangChain & LangGraph** agentic retrieval and reasoning engine. It parses, indexes, queries, and reasons across complex documents (PDFs, Markdown, relational Tables, Diagrams, and Figures) with verified provenance citations and transparent scratchpad observability.

Key capabilities:
- Hybrid Router-ReAct LangGraph architecture with a fast path (< 2s) and bounded agent loop
- Dense retrieval with local BGE Cross-Encoder re-ranking
- Read-only SQL against structured tabular data
- CLIP embedding visual similarity search over figures
- LLM-as-judge answer verification with inline bracket citations
- RAGAS benchmarking harness (Faithfulness, Answer Relevancy, Context Precision, Context Recall)

See the [project root README](../README.md) for the full guide, quickstart, and setup instructions.
