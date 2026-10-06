# Naive RAG Baseline Pipeline

This folder defines the interface contracts for a **Traditional / Naive RAG Pipeline**.

## Architecture Comparison
- **Naive Pipeline:** Linear single-pass execution:
  `Query -> Vector Embed -> Cosine Similarity -> Prompt Stuffing -> Direct Completion`
- **Contrast with Slate Agentic Pipeline:**
  The naive pipeline has:
  - ❌ No query intent classification or modality routing
  - ❌ No multi-hop subquery decomposition
  - ❌ No cross-encoder reranking
  - ❌ No Corrective RAG (CRAG) quality check or query reformulation
  - ❌ No multi-store fusion (blind to SQL tables and visual images)
  - ❌ No post-generation faithfulness verification
