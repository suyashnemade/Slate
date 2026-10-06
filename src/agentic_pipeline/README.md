# Slate Agentic Pipeline

This folder encapsulates the **Agentic Multi-Agent Architecture** of Slate.

## Core Characteristics
- **Orchestration:** LangGraph State Machine (`QueryGraph` & `IngestionGraph`).
- **Autonomous Reasoning:**
  - Query Understanding & Complexity Routing (Intent, Modality).
  - Multi-hop Query Decomposition Subgraph.
  - Corrective RAG (CRAG) self-grading and Query Correction Subgraph.
  - Modality-aware reasoning (Tables & Vision).
  - Post-generation verification (LLM-as-judge) and Provenance Citation extraction.
