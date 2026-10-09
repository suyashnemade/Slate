# Specification: Two-Track Architecture & Codebase Simplification

> **Status:** `ready-for-agent`
> **Feature:** Clean Architectural Separation (Naive Baseline vs Multimodal Agentic Pipeline) & Dead Code Pruning
> **Corpus:** `suyashnemade/Slate`

---

## Problem Statement

Slate is designed as a multimodal document intelligence system capable of handling complex research queries over unstructured text, structured tables, and visual diagrams. However, the codebase previously suffered from architectural entanglement and historical bloat:

1. **Lack of a True Comparative Baseline:** There was no clean, isolated "naive RAG" baseline to benchmark the agentic system against. Code for ingestion, vector search, and generation was tightly interwoven with complex state machine logic, making fair scientific evaluation (measuring Faithfulness, Answer Relevancy, and Latency improvements) difficult.
2. **Entangled Ingestion & Storage:** Document ingestion lacked a clear separation between simple single-store text chunking and multimodal multi-store routing (extracting tabular data into relational tables, visual diagrams into image storage, and prose into semantic vector spaces).
3. **Dead Scaffolding & Ghost Code:** Early development left behind uncalled standalone subgraphs, obsolete routing wrappers, disconnected node functions in the query state machine, and pass-through no-op nodes. This increased cognitive load for developers and saturated LLM agent context windows with irrelevant tokens.
4. **Circular Import Fragility:** Tight coupling between storage modules, ingestion components, and higher-level graph definitions introduced module-level import circularities.

---

## Solution

Establish a clean, modern **Two-Track Architecture** underpinned by a shared multi-store persistence layer:

1. **Track 1: Naive RAG Pipeline (`naive_pipeline`):**
   - Provide a lean, dependency-minimal linear baseline.
   - **Ingestion:** Pure text-based sliding window / recursive chunking indexing directly into the vector database.
   - **Retrieval:** Standard cosine-similarity dense vector retrieval without reranking or query expansion.
   - **Generation:** Single-pass context stuffing into a standardized prompt template for direct LLM synthesis.
2. **Track 2: Agentic Multimodal Pipeline (`agentic_pipeline`):**
   - Provide an autonomous, adaptive LangGraph state machine.
   - **Ingestion:** Multimodal extraction routing tabular data to structured relational storage, visual figures to image storage, and text chunks to vector storage with cross-modal linkages.
   - **Query Execution:** Intelligent query classification branching between an ultra-fast path (<2s single-pass retrieval + cross-encoder rerank) and a bounded ReAct tool loop (autonomous tool invocation for Text-to-SQL tabular queries, figure caption lookups, and semantic text searches, bounded at 3 iterations).
   - **Verification:** Self-corrective retrieval assessment (CRAG) and LLM-as-judge citation verification.
3. **Shared Foundation:**
   - Unified multi-store storage engine (relational table store, vector store, image store) accessible to both pipelines.
   - Shared FastAPI endpoints and benchmark evaluation harnesses.
4. **Surgical Simplification:**
   - Eliminate all uncalled standalone subgraph files, obsolete routing helpers, and dead pass-through nodes while preserving 100% functional compatibility and passing all existing tests.

---

## User Stories

### User Stories for System Evaluators & Researchers
1. As an evaluation researcher, I want a dedicated linear naive RAG pipeline, so that I have a clean scientific control to benchmark the agentic pipeline against.
2. As an evaluation researcher, I want both naive and agentic pipelines to expose a uniform query execution interface, so that the evaluation harness can test both systems with identical input datasets and metric extractors.
3. As an evaluation researcher, I want to compare end-to-end query latency between the naive baseline, the agentic fast path, and the agentic ReAct loop, so that I can quantify the performance cost of autonomous reasoning.
4. As an evaluation researcher, I want to evaluate retrieval precision and recall on tabular questions, so that I can prove the superiority of structured SQL tool execution over naive semantic chunk search.

### User Stories for End Users & API Consumers
5. As an end-user asking a simple factual question, I want the system to respond in under 2 seconds, so that I am not delayed by unnecessary multi-step reasoning loops.
6. As an end-user asking a complex question comparing multiple financial quarters, I want the agentic pipeline to autonomously break down the question and query all relevant data, so that I receive a comprehensive, synthesised answer.
7. As an end-user querying tabular data, I want exact aggregations (totals, averages, filters) executed via SQL, so that I avoid numerical hallucinations common in text-only generation.
8. As an end-user asking about diagrams, architectures, or charts, I want visual figures retrieved and described, so that multimodal context informs the answer.
9. As an auditor reviewing system outputs, I want every factual claim accompanied by exact document provenance citations, so that I can independently verify source authenticity.
10. As a frontend client developer, I want the API query endpoints to return a consistent response schema with citations and agent scratchpad details, so that UI interaction remains stable and predictable.

### User Stories for Developers & Maintainers
11. As a software engineer navigating the repository, I want every source file to trace directly to production execution, so that I never waste time deciphering orphaned code.
12. As an AI coding assistant, I want a concise codebase without redundant boilerplate, so that my context window is utilized efficiently for high-leverage architectural tasks.
13. As a backend developer, I want clear dependency boundaries between storage, ingestion, and query orchestration, so that circular imports never block module loading or testing.
14. As a platform maintainer, I want all background errors and service degradations recorded in structured warning state rather than swallowed silently, so that operational issues are immediately observable.
15. As a test runner, I want the entire automated test suite to run quickly and pass 100% green without flaky dependencies, so that CI/CD pipelines provide dependable feedback.

---

## Implementation Decisions

### 1. Two-Track Pipeline Organization
- The application separates the naive baseline and the agentic implementation into distinct top-level architectural tracks.
- The **naive track** encapsulates:
  - Linear ingestion (pure text chunking and vector indexing).
  - Pure semantic retriever (top-k dense vector search).
  - Linear generator (basic prompt formatting and completion).
  - Orchestrating pipeline class providing `ingest_document` and `answer_query`.
- The **agentic track** encapsulates:
  - Multimodal ingestion (table extraction to relational store, figures to image store, prose to vector store).
  - Hybrid router-ReAct LangGraph state machine.
  - Typed agent tools (vector text search, relational Text-to-SQL, visual figure lookup).
  - Orchestrating pipeline class providing backward-compatible APIs.

### 2. Shared Storage & Common Infrastructure
- Storage engines (vector database, relational table database, visual image filesystem) reside in a shared foundation module.
- High-level orchestration layers access storage via clean dependency injection.
- Import boundaries are strictly enforced: storage modules must never eagerly import from orchestration or graph modules, and graph modules must import storage components without triggering circular references.

### 3. State Machine Streamlining
- The query state machine eliminates pass-through no-op nodes that perform no state transitions or data enrichment.
- Uncalled function definitions that are not registered in the compiled graph structure are removed.
- Common prompt formatting and structured JSON extraction routines are consolidated into unified helpers.
- The query state contract maintains complete fidelity, ensuring warning tracking, scratchpad histories, citations, and degraded state flags remain fully compatible with external consumers.

### 4. Dead Code Pruning
- All orphaned standalone subgraphs whose functionality is already internalized within the primary state machine are decommissioned.
- Standalone legacy routing helpers and standalone retrieval wrappers are removed in favor of the active hybrid classifier and shared vector store.
- Any test files that exclusively tested decommissioned abstractions without exercising production runtime paths are pruned.

---

## Testing Decisions

### Seams to Test
Testing will focus on the **highest available seams** across the architecture to ensure maximum coverage of external behaviors with minimal coupling to internal implementation details:

1. **Pipeline Interface Seam (`answer_query` & `ingest_document`) [Primary Seam]:**
   - Both the naive baseline and the agentic pipeline are exercised through their primary execution entrypoints.
   - Verifies end-to-end behavior: document processing, query routing (fast path vs ReAct loop), structured answer generation, and citation output.
2. **ReAct Tools Seam (`create_react_tools`) [Secondary Seam]:**
   - Tests autonomous tool execution against underlying storage layers (dense search, SQL execution, figure lookup) with valid inputs and edge-case error recovery.
3. **FastAPI Endpoints Seam (`TestClient(app)`) [HTTP Seam]:**
   - Tests REST contracts for project creation, document ingestion, and query execution, ensuring serialization and schema consistency.

### What Makes a Good Test
- Tests verify observable system behavior (inputs, outputs, citations, status flags, response formats) rather than private helper functions.
- Deterministic execution: external LLM and embedding calls are mocked in unit/regression tests to ensure fast, zero-flake CI test runs.
- Edge cases test graceful degradation (e.g. malformed SQL, empty search results, missing visual metadata) and verify structured warnings are propagated.

### Prior Art
- Existing test suites covering query graph routing, ReAct tool execution, storage engines, and FastAPI endpoints provide the testing framework and mock patterns.

---

## Out of Scope

- Implementing Graph RAG or external graph databases (e.g., Neo4j).
- Rewriting the frontend React application or changing UI layout designs.
- Modifying underlying embedding models or cross-encoder weights.
- Introducing cloud-managed vector databases (ChromaDB local persistence remains the target).
- Adding new user-facing chat features or third-party OAuth integrations.

---

## Further Notes

- Detailed codebase inventory, component structures, and data flows are documented in `PROJECT_UNDERSTANDING/`.
- All historical session notes are maintained in `handoff/`.
- Benchmarking results between the naive and agentic tracks will be logged via `evaluate.py`.
