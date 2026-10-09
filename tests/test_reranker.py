import pytest
from unittest.mock import MagicMock, patch
from src.storage.reranker import BGEReranker
from src.agentic_pipeline.retrieval.retrieval_graph import reranking, QueryState


def test_bge_reranker_candidates_scoring():
    reranker = BGEReranker()
    candidates = [
        {"content": "Apples are delicious fruits.", "score": 0.5, "source": "fruits.txt", "page": 1},
        {"content": "Quantum physics describes subatomic particles.", "score": 0.4, "source": "physics.txt", "page": 2},
    ]

    # Test with candidates keyword argument
    results = reranker.rerank(query="What is quantum mechanics?", candidates=candidates, top_k=2)

    assert isinstance(results, list)
    assert len(results) == 2
    for item in results:
        assert "content" in item
        assert "reranker_score" in item or "rerank_score" in item
        assert "source" in item


def test_bge_reranker_empty_candidates():
    reranker = BGEReranker()
    results = reranker.rerank(query="test", candidates=[])
    assert results == []


def test_graph_reranking_node_success():
    evidence = [
        {"content": "DocMind agentic RAG system.", "source": "a.pdf", "page": 1, "score": 0.6},
        {"content": "Cooking recipes for pasta.", "source": "b.pdf", "page": 2, "score": 0.3},
    ]
    state: QueryState = {
        "project_id": "test_proj",
        "query": "How does DocMind RAG work?",
        "retrieved_evidence": evidence,
        "warnings": [],
        "degraded_state": False,
    }

    new_state = reranking(state)

    assert "reranked_evidence" in new_state
    assert len(new_state["reranked_evidence"]) == 2
    top = new_state["reranked_evidence"][0]
    assert "rerank_score" in top
    # Verify warnings is empty or not degraded on normal execution
    assert new_state.get("degraded_state") is False


def test_graph_reranking_node_handles_error_with_warning_and_degraded_state():
    evidence = [
        {"content": "DocMind system.", "source": "a.pdf", "page": 1, "score": 0.6},
    ]
    state: QueryState = {
        "project_id": "test_proj",
        "query": "test query",
        "retrieved_evidence": evidence,
        "warnings": [],
        "degraded_state": False,
    }

    # Force BGEReranker to fail
    with patch("src.agentic_pipeline.retrieval.graph.BGEReranker.get_instance", side_effect=RuntimeError("Model crashed")):
        new_state = reranking(state)

    assert "reranked_evidence" in new_state
    assert len(new_state["reranked_evidence"]) == 1
    # Fallback still provides evidence sorted by score
    assert new_state["reranked_evidence"][0]["content"] == "DocMind system."
    # Error should NOT be silently swallowed; state must record warning and degraded flag
    assert new_state.get("degraded_state") is True
    assert len(new_state.get("warnings", [])) > 0
    assert any("Reranking failed" in w or "Model crashed" in w for w in new_state["warnings"])
