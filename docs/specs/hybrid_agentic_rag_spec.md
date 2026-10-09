# Specification: Hybrid Agentic RAG System

> **Status:** Ready for Agent (`ready-for-agent`)
> **Feature:** True Agentic Restructuring via Hybrid Router-ReAct LangGraph Pipeline

---

## Problem Statement

Slate was envisioned as a portfolio-grade multimodal agentic document intelligence system. However, an architectural audit revealed that key agentic features are currently either hardcoded with string heuristics (e.g. `query_understanding` checking `if "compare" in query`) or failing silently behind broad `try ... except Exception: pass` blocks (e.g. the BGE Cross-Encoder reranker crashing due to keyword argument mismatch, and multi-store table/image indexing failing due to constructor parameter mismatches).

Users asking complex, multi-hop, or tabular questions experience degraded answers because the system silently falls back to naive dense text search, unable to adaptively discover information across structured tables, diagrams, and separate documents.

---

## Solution

Transform Slate into a robust, genuinely agentic system by implementing a **Hybrid Router-ReAct Pattern** in LangGraph:
1. **Intelligent Query Classification:** Replace static string pattern matching with a fast, structured LLM classifier that analyzes user intent, complexity, and target modalities.
2. **Dual-Track Execution Flow:**
   - **Fast Path:** Simple factual lookups follow an optimized single-pass route (Dense Search $\to$ Cross-Encoder Rerank $\to$ Direct Synthesis), responding in < 2 seconds.
   - **Bounded ReAct Agent Loop:** Complex multi-hop, comparative, or quantitative queries activate an autonomous ReAct tool loop equipped with a hard guardrail (`max_iterations = 3`).
3. **Real Tool Capabilities:** Give the agent real tools to execute dense text searches, run Text-to-SQL queries over SQLite tabular data, and search image/diagram captions.
4. **Zero Silent Fallbacks:** Remove swallowing `except Exception: pass` blocks, replacing them with structured logging and observable `degraded_state` warnings.
5. **Audited Verification:** Ensure the LLM-as-judge grader and citation builder accurately verify claims against retrieved context with exact document provenance.

---

## User Stories

1. As a research analyst, I want to ask simple factual questions about a document, so that I receive immediate, cited answers in under 2 seconds without waiting for an unnecessary multi-step agent scratchpad loop.
2. As a financial analyst, I want to ask comparative questions across multiple quarters or documents, so that the agent autonomously breaks down the comparison and retrieves evidence for all sides.
3. As an investigator, I want to query numerical data contained in uploaded tables, so that the agent executes exact SQL aggregations (averages, totals, filters) instead of guessing numbers from fuzzy text embeddings.
4. As a technical reader, I want to ask questions referencing diagrams and charts, so that the agent retrieves visual caption data and factors visual relations into its answer.
5. As a compliance auditor, I want every factual assertion to cite its source document and page number, so that I can independently verify the veracity of the AI's claims.
6. As a user, I want the system to reformulate my search query if initial retrieval results are poor, so that I get relevant answers even if my initial question used ambiguous phrasing.
7. As a developer, I want all component errors and exceptions to be explicitly logged rather than silently swallowed, so that system degradation is immediately diagnosable.
8. As a developer, I want the agent loop to have a hard iteration ceiling (`max_iterations = 3`), so that the system never enters an infinite loop or blows through token budgets.
9. As a benchmark evaluator, I want to run quantitative evaluation datasets against the pipeline, so that I can mathematically track improvements in Faithfulness, Answer Relevancy, Context Precision, and Context Recall.
10. As a frontend user, I want to see confidence badges and source citation previews in the chat UI, so that I understand which document passages substantiated each response.

---

## Implementation Decisions

### 1. Hybrid Pipeline Topology
- The query state machine (`QueryGraph`) will branch conditionally after query classification:
  - If `complexity == "simple"`, transition directly to `fast_retrieval` $\to$ `reranking` $\to$ `synthesis`.
  - If `complexity == "complex"`, transition to the `agent_reasoning` node, which invokes the tool-calling loop.
- The ReAct loop will be bounded by a maximum iteration counter (`max_iterations = 3`) embedded directly in the graph state.

### 2. Tool Architecture
- The agent will have access to three strictly typed Pydantic tools:
  - `search_text_chunks`: Dense ChromaDB search re-scored with the local BGE Cross-Encoder reranker.
  - `query_table_sql`: Safe, read-only SQL execution against SQLite `TableStore`.
  - `search_figures`: Visual metadata search against `ImageStore`.
- Tool execution errors will be returned directly into the agent's observation scratchpad to allow immediate self-correction.

### 3. Reranker & Retrieval Fixes
- Fix the argument passing to `BGEReranker.rerank` so that candidate objects are formatted correctly as a list of dictionaries with content strings, eliminating the runtime `TypeError`.
- Implement explicit logging for any model unavailability, recording warning flags into `QueryState.warnings`.

### 4. Multi-Store Ingestion
- Update `IngestionGraph` to pass the correct database path into `TableStore` and base directory into `ImageStore`.
- Tabular files (CSV, TSV, extracted PDF tables) will be registered with clean column names and row values in SQLite.

---

## Testing Decisions

### What Makes a Good Test
- Tests must verify observable behavior (inputs $\to$ outputs, state transitions, tool invocations) rather than internal private variables.
- Mock external network calls to LLM providers during unit testing to ensure deterministic, fast CI/CD execution.
- Integration tests must verify that complex queries trigger tool execution while simple queries follow the fast path.

### Modules to be Tested
- `tests/test_query_graph.py`: Verify that simple vs. complex routing correctly branches to the fast path or tool loop.
- `tests/test_react_tools.py`: Test `search_text_chunks`, `query_table_sql`, and `search_figures` with valid and invalid inputs.
- `tests/test_reranker.py`: Verify that `BGEReranker.rerank` correctly scores candidate chunks without runtime errors.
- `tests/test_ingestion_stores.py`: Verify that tabular and image metadata are successfully stored and retrieved.

### Prior Art
- Existing unit tests in `tests/test_query_graph.py` and `tests/test_routing_and_multi_hop.py` provide the structure for testing state transitions.

---

## Out of Scope

- Graph RAG / Knowledge Graph generation (e.g. Neo4j).
- HyDE (Hypothetical Document Embeddings) and RAPTOR tree indexing (explicitly excluded).
- End-to-end multimodal model training (we use pre-trained embedding and inference models).

---

## Further Notes

- Full architectural context, workflows, and evaluation audits are maintained in [`PROJECT_UNDERSTANDING/`](file:///d:/Projects/Slate/PROJECT_UNDERSTANDING/README.md).
- Prior session handoffs are archived in [`handoff/`](file:///d:/Projects/Slate/handoff/).
