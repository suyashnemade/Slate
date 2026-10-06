"""
Unit tests for the 18-node QueryGraph state machine and subgraphs.
"""
import pytest
from src.graphs.query.graph import (
    load_project,
    resolve_document_mentions,
    query_understanding,
    determine_complexity,
    context_assembly,
    citation_builder,
    QueryGraph,
)
from src.graphs.subgraphs.query_decomposition_subgraph import QueryDecompositionSubgraph
from src.graphs.subgraphs.query_correction_subgraph import QueryCorrectionSubgraph


def test_query_understanding_and_mentions():
    state = {"query": "Compare the performance in @report.pdf with last year"}
    state = resolve_document_mentions(state)
    assert "report.pdf" in state["mentioned_documents"]
    assert "@report.pdf" not in state["query"]

    state = query_understanding(state)
    assert state["intent"] == "comparative"


def test_query_decomposition():
    subgraph = QueryDecompositionSubgraph()
    queries = subgraph.decompose("What are the differences between Transformer and RNN architectures?")
    assert len(queries) >= 1


def test_crag_logic_and_branching():
    corrector = QueryCorrectionSubgraph()
    res = corrector.correct("attn is all u need")
    assert len(res) > 0


def test_context_assembly_and_citations():
    evidence = [
        {"source": "paper.pdf", "page": 3, "content": "The Transformer uses 6 layers.", "rerank_score": 0.95}
    ]
    state = {"reranked_evidence": evidence}
    state = context_assembly(state)
    assert "paper.pdf" in state["context"]
    assert "The Transformer uses 6 layers." in state["context"]

    state = citation_builder(state)
    assert len(state["citations"]) == 1
    assert state["citations"][0]["source"] == "paper.pdf"
    assert state["citations"][0]["page"] == 3


def test_simple_query_routes_to_fast_path():
    """Verify that simple queries bypass the ReAct loop (0 iterations)."""
    qg = QueryGraph()
    resp = qg.answer_query(
        project_id="test_fast_path",
        query="What is the capital of France?",
        grade_response=False,
    )
    assert resp["routing"]["complexity"] == "simple"
    assert resp["react_iterations"] == 0
    assert resp["scratchpad"] == []
    assert "answer" in resp


def test_complex_query_routes_to_react_loop():
    """Verify that complex multi-hop or comparative queries trigger the ReAct tool loop."""
    qg = QueryGraph()
    resp = qg.answer_query(
        project_id="test_react_loop",
        query="Compare the revenue metrics across table 1 and table 2 and analyze the differences",
        grade_response=False,
    )
    assert resp["routing"]["complexity"] == "complex"
    assert resp["react_iterations"] >= 1
    assert len(resp["scratchpad"]) >= 1
    assert "answer" in resp


def test_react_guardrail_hard_cap_at_3():
    """Verify that the ReAct loop hard-caps at 3 iterations even if tool action is requested."""
    from src.graphs.query.graph import agent_reasoning, should_continue_react

    # Test agent_reasoning clamps at 3
    state_at_limit = {
        "query": "Complex query",
        "react_iterations": 3,
        "scratchpad": [{"iteration": 1}, {"iteration": 2}, {"iteration": 3}],
        "modalities": ["tables"],
    }
    next_state = agent_reasoning(state_at_limit)
    assert next_state["next_action"] == "synthesize"
    assert next_state["tool_call"] is None

    # Test conditional edge enforces synthesize at iterations >= 3
    state_forcing_tool = {
        "react_iterations": 3,
        "next_action": "tool",
        "tool_call": {"name": "search_text_chunks", "args": {"query": "test"}},
    }
    decision = should_continue_react(state_forcing_tool)
    assert decision == "synthesize"


def test_execute_tool_node_accumulates_scratchpad_and_evidence():
    """Verify execute_tool_node increments iterations, appends observations, and parses evidence."""
    from src.graphs.query.graph import execute_tool_node

    initial_state = {
        "project_id": "test_exec_node",
        "react_iterations": 0,
        "scratchpad": [],
        "retrieved_evidence": [],
        "tool_call": {
            "name": "search_text_chunks",
            "args": {"query": "Transformers", "top_k": 2},
            "thought": "Searching for transformer references",
        },
    }

    updated = execute_tool_node(initial_state)
    assert updated["react_iterations"] == 1
    assert len(updated["scratchpad"]) == 1
    assert updated["scratchpad"][0]["tool_name"] == "search_text_chunks"
    assert "observation" in updated["scratchpad"][0]
    assert updated["tool_call"] is None

