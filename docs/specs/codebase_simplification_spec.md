# Specification: Codebase Simplification & Dead Code Pruning (Phase 2)

> **Status:** Ready for Agent (`ready-for-agent`)
> **Feature:** Phase 2 Deep Architecture Simplification & Dead Scaffolding Elimination
> **Corpus:** `suyashnemade/Slate`

---

## Problem Statement

Slate's core hybrid agentic features are fully implemented and verified with all 43 tests passing. However, the codebase retains significant historical scaffolding and structural complexity inherited from earlier iterations:

1. **Orphaned Subgraph Layer:** Multiple standalone subgraph modules (`src/graphs/subgraphs/`) were created early on but are never executed during production queries because `src/graphs/query/graph.py` implements its own node logic inline.
2. **Orphaned Routing & Retrieval Modules:** Legacy routing engines (`src/routing/`) and standalone retriever wrappers (`src/retrieval/`) exist as separate modules, bypassing the hybrid classifier and ChromaDB client used by the actual agent.
3. **QueryGraph Monolith:** `src/graphs/query/graph.py` spans nearly 1,000 lines due to disconnected node definitions (such as `query_decomposition` defined but omitted from the compiled graph), dummy pass-through nodes (`query_router`), and duplicated prompt/error-handling logic across the fast-track and ReAct tracks.

This unnecessary code surface area slows down developer comprehension, increases maintenance overhead, wastes context tokens for coding agents, and creates "ghost code" that obscures what actually runs in production.

---

## Solution

Perform a surgical, test-driven simplification of the codebase:

1. **Prune Orphaned Scaffolding:** Permanently delete dead, uncalled modules (`src/graphs/subgraphs/`, `src/routing/`, `src/retrieval/`) and their dedicated isolation tests, retaining only the tests that exercise actual production execution paths.
2. **Streamline QueryGraph (`graph.py`):** Refactor the 984-line state machine into a cohesive, ~500-line module by removing no-op pass-through nodes, removing disconnected node definitions, and consolidating repetitive prompt generation and JSON extraction helpers.
3. **Retain 100% Backward Compatibility:** Preserve the public API surface (`QueryGraph.answer_query`, `SlatePipeline.answer_query`, ReAct tools, and FastAPI REST endpoints) so that all external interfaces and existing behaviors remain strictly identical.

---

## User Stories

1. As a developer reading the codebase, I want every file in `src/` to trace directly to production execution, so that I don't waste time understanding or maintaining dead code.
2. As an AI agent working on Slate, I want a concise, deep module structure, so that my context window is not saturated by redundant boilerplate and duplicate wrappers.
3. As a platform engineer, I want the QueryGraph state machine to contain only nodes that actually transition state, so that system telemetry and state debugging are clean and predictable.
4. As a research engineer running evaluations, I want the linear `naive_pipeline` and the multimodal `agentic_pipeline` to share the common storage layer without circular imports, so that before-and-after benchmarks remain reproducible.
5. As an API client, I want `POST /api/projects/{id}/query` to execute with the exact same response schema, citations, and latency after simplification, so that no frontend or consumer breaks.
6. As a frontend engineer, I want the ReAct scratchpad and citation pills to display identical structured telemetry, so that UI interaction is unchanged.
7. As a test runner, I want the test suite to execute fast and pass 100% green without flaky dependencies on dead abstractions.
8. As a repository maintainer, I want git diffs to show a net reduction of over 1,200 lines of code on GitHub, so that the codebase is lightweight, auditable, and production-ready.

---

## Implementation Decisions

### 1. Module Pruning & Deletion
- **Delete `src/graphs/subgraphs/` (5 files, 510 LOC):**
  - All node behavior for retrieval, citation formatting, reasoning, and CRAG is already handled by `QueryGraph` inline. Any lightweight helpers needed for tests (such as CRAG query reformulation) will be consolidated cleanly in `src/agentic_pipeline/graphs/`.
- **Delete `src/routing/` (3 files, 270 LOC):**
  - Modality detection, complexity assessment, and fast-vs-react branching are executed directly by `query_understanding` and `determine_complexity` in `QueryGraph`.
- **Delete `src/retrieval/` (2 files, 76 LOC):**
  - Dense retrieval is provided by `src/storage/chroma_store.py` for storage and `src/naive_pipeline/retriever.py` for naive search.
- **Delete Orphaned Tests:**
  - Remove `tests/test_routing_and_multi_hop.py` (which only tests the dead router).

### 2. Streamlining `QueryGraph` (`src/graphs/query/graph.py`)
- **Eliminate Pass-Through No-Op Nodes:**
  - Remove `query_router` (which simply returns `state` without action); route directly from `determine_complexity` to `hierarchical_retrieval` on the simple branch.
- **Remove Disconnected Function Definitions:**
  - Remove `query_decomposition` function which is defined but never added to `build_query_graph`.
- **Extract & Consolidate LLM Helpers:**
  - Centralize JSON parsing and LLM invocations for classifier, ReAct reasoner, and verification judge using a concise helper function.
- **Maintain Exact State Schema:**
  - `QueryState` schema, warning trackers, scratchpad keys, and degraded state flags remain identical to preserve frontend compatibility.

---

## Testing Decisions

### Seams to Test
The feature will be verified exclusively at the **highest existing seams**:
1. **QueryGraph Seam (`QueryGraph.answer_query`)**: Tested via [`tests/test_query_graph.py`](file:///d:/Projects/Slate/tests/test_query_graph.py) and [`tests/test_e2e_pipeline.py`](file:///d:/Projects/Slate/tests/test_e2e_pipeline.py). Tests input-to-output answer generation, fast-path routing, bounded ReAct tool iterations, and citation generation.
2. **ReAct Tools Seam (`create_react_tools`)**: Tested via [`tests/test_react_tools.py`](file:///d:/Projects/Slate/tests/test_react_tools.py). Tests typed Pydantic tool execution against SQLite, ChromaDB, and ImageStore.
3. **FastAPI Endpoints Seam (`TestClient(app)`)**: Tested via [`tests/test_api_endpoints.py`](file:///d:/Projects/Slate/tests/test_api_endpoints.py). Tests HTTP contract and serialization.
4. **Naive Pipeline Seam (`NaiveRAGPipeline`)**: Tested via [`tests/test_storage_and_retrieval.py`](file:///d:/Projects/Slate/tests/test_storage_and_retrieval.py). Tests linear ingestion, retrieval, and prompt formatting.

### Quality Criteria
- No internal private methods will be tested; tests must verify observable behavior (answers, citations, scratchpad steps, status codes).
- The test suite must remain **100% green**.

---

## Out of Scope

- Changes to frontend UI logic or React components in `ui/frontend/`.
- Changing database schemas in SQLite (`data/slate.db`) or ChromaDB collections.
- Rewriting embedding models or switching reranker architectures.
- Adding new user-facing features or new API routes.

---

## Further Notes

- This specification completes Phase 2 of the codebase reduction plan documented in [`PROJECT_UNDERSTANDING/components/codebase_inventory.md`](file:///d:/Projects/Slate/PROJECT_UNDERSTANDING/components/codebase_inventory.md).
- Upon execution, the active Python codebase in `src/` will shrink from ~4,400 LOC to ~2,800 LOC, achieving maximal architectural leverage.
