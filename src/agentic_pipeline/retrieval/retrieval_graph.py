from datetime import datetime, timezone
import json
import logging
import re
from typing import Any, Dict, List, Literal, Optional, TypedDict
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from .chat_model import get_chat_model
from ...config import settings
from ...storage.chroma_store import ChromaStore
from ...storage.chat_store import ChatStore
from ...storage.reranker import BGEReranker
from ...storage.table_store import TableStore
from ...storage.image_store import ImageStore
from ...evaluation.grader import LLMGrader
from .tools import (
    create_react_tools,
    search_text_chunks,
    query_table_sql,
    search_figures,
)

logger = logging.getLogger(__name__)


class QueryState(TypedDict, total=False):
    """State schema for the query pipeline."""
    project_id: str
    query: str
    chat_id: Optional[str]
    top_k: int
    grade_response: bool

    # Query understanding
    intent: str  # factual, comparative, procedural, exploratory
    complexity: str  # simple, complex
    modalities: List[str]
    subqueries: List[str]
    mentioned_documents: List[str]
    conversation_history: List[Dict[str, Any]]

    # Bounded ReAct agent loop
    react_iterations: int
    scratchpad: List[Dict[str, Any]]
    next_action: str  # "tool", "synthesize"
    tool_call: Optional[Dict[str, Any]]

    # Retrieval
    retrieved_evidence: List[Dict[str, Any]]
    reranked_evidence: List[Dict[str, Any]]
    retry_count: int

    # Generation
    context: str
    answer: str
    citations: List[Dict[str, Any]]

    # Verification
    grade: Optional[Dict[str, Any]]
    verified: bool

    # Observable warning and degraded state tracking
    warnings: List[str]
    degraded_state: bool


# ============================================================================
# Node Implementations
# ============================================================================

def load_project(state: QueryState) -> QueryState:
    """Initialize project context and load conversation history."""
    project_id = state.get("project_id", "default")
    chat_id = state.get("chat_id")
    top_k = state.get("top_k") or settings.TOP_K
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    conversation_history = []
    if chat_id:
        try:
            chat_store = ChatStore()
            conversation_history = chat_store.get_messages(chat_id)
        except Exception as e:
            logger.warning(f"Failed to load chat history for chat_id '{chat_id}': {e}")
            warnings.append(f"Failed to load chat history: {e}")

    return {
        **state,
        "project_id": project_id,
        "top_k": top_k,
        "conversation_history": conversation_history,
        "retry_count": 0,
        "react_iterations": 0,
        "scratchpad": [],
        "next_action": "tool",
        "tool_call": None,
        "retrieved_evidence": [],
        "reranked_evidence": [],
        "citations": [],
        "grade": None,
        "verified": False,
        "warnings": warnings,
        "degraded_state": degraded,
    }


def resolve_document_mentions(state: QueryState) -> QueryState:
    """Parse @document mentions from query."""
    query = state.get("query", "")
    pattern = r"@([\w\-\.]+(?:\.\w+)?)"
    mentions = re.findall(pattern, query)
    clean_query = re.sub(r"@[\w\-\.]+(?:\.\w+)?", "", query).strip()
    return {
        **state,
        "query": clean_query if mentions else query,
        "mentioned_documents": mentions,
    }


def query_understanding(state: QueryState) -> QueryState:
    """Classify query intent, modalities, and complexity using structured LLM with robust fallback."""
    query = state.get("query", "").strip()
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    # Heuristic baseline classification
    query_lower = query.lower()
    intent = "factual"
    complexity = "simple"
    modalities = ["text"]

    if any(w in query_lower for w in ["compare", "versus", "vs", "difference", "contrast"]):
        intent = "comparative"
        complexity = "complex"
    elif any(w in query_lower for w in ["how to", "steps", "procedure", "process"]):
        intent = "procedural"
    elif any(w in query_lower for w in ["explore", "tell me about", "overview", "describe"]):
        intent = "exploratory"

    if any(w in query_lower for w in ["table", "row", "column", "data", "number", "statistics", "sql", "sum", "average", "total", "count"]):
        if "tables" not in modalities:
            modalities.append("tables")
        complexity = "complex"

    if any(w in query_lower for w in ["image", "figure", "diagram", "photo", "picture", "chart", "plot"]):
        if "images" not in modalities:
            modalities.append("images")
        complexity = "complex"

    if len(query.split()) > 20 or any(w in query_lower for w in ["and also", "additionally", "furthermore", "both"]):
        complexity = "complex"

    # Attempt structured LLM classification when available
    try:
        llm = get_chat_model()
        classification_prompt = (
            "You are a query classifier for an agentic document search system.\n"
            "Analyze the query and classify:\n"
            "- intent: 'factual', 'comparative', 'procedural', or 'exploratory'\n"
            "- complexity: 'simple' (direct factual lookup in 1 document) or 'complex' (multi-hop, comparative, tabular aggregation, diagrams, or multi-step analysis)\n"
            "- modalities: list from ['text', 'tables', 'images']\n\n"
            f"Query: {query}\n\n"
            "Respond ONLY with valid JSON in this exact structure:\n"
            '{"intent": "factual", "complexity": "simple", "modalities": ["text"]}\n'
        )
        res = llm.invoke([SystemMessage(content="Respond strictly with JSON."), HumanMessage(content=classification_prompt)])
        content = res.content if hasattr(res, "content") else str(res)
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            data = json.loads(json_match.group(0))
            if "intent" in data and data["intent"] in ("factual", "comparative", "procedural", "exploratory"):
                intent = data["intent"]
            if "complexity" in data and data["complexity"] in ("simple", "complex"):
                complexity = data["complexity"]
            if "modalities" in data and isinstance(data["modalities"], list):
                valid_mods = [m for m in data["modalities"] if m in ("text", "tables", "images")]
                if valid_mods:
                    modalities = valid_mods
                    if "text" not in modalities:
                        modalities.insert(0, "text")
            if "tables" in modalities or "images" in modalities or intent == "comparative":
                complexity = "complex"
    except Exception as e:
        logger.debug(f"LLM query classification unavailable: {e}. Preserving heuristic classification.")

    return {
        **state,
        "intent": intent,
        "complexity": complexity,
        "modalities": modalities,
        "warnings": warnings,
        "degraded_state": degraded,
    }


def determine_complexity(state: QueryState) -> QueryState:
    """Determine if query is simple or complex."""
    query = state.get("query", "")
    intent = state.get("intent", "factual")
    modalities = state.get("modalities", ["text"])
    existing_complexity = state.get("complexity", "simple")

    is_complex = (
        existing_complexity == "complex"
        or intent in ("comparative", "procedural")
        or "tables" in modalities
        or "images" in modalities
        or len(query.split()) > 20
        or any(w in query.lower() for w in ["and also", "additionally", "furthermore", "both"])
    )

    return {**state, "complexity": "complex" if is_complex else "simple"}


class QueryDecompositionSubgraph:
    """Helper that breaks complex multi-hop queries into atomic sub-questions."""

    def decompose(self, query: str) -> List[str]:
        try:
            llm = get_chat_model()
            system_prompt = (
                "You are an expert query decomposition assistant for an advanced RAG system. "
                "Break complex, multi-hop, or comparative questions into 2 to 4 simple, "
                "self-contained sub-queries that can be retrieved independently.\n"
                "Return ONLY the sub-queries, one per line. If the query is already simple, return only the original query."
            )
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Query: {query}"),
            ]
            response = llm.invoke(messages)
            lines = [line.strip().lstrip("-*0123456789. ") for line in response.content.split("\n") if line.strip()]
            subqueries = [l for l in lines if len(l) > 8]
            if subqueries:
                return subqueries[:4]
        except Exception:
            pass
        return [query]


class QueryCorrectionSubgraph:
    """Helper that reformulates search queries when evidence quality is low."""

    def correct(self, query: str) -> str:
        try:
            llm = get_chat_model()
            system_prompt = (
                "You are an expert search query optimization assistant in a Corrective RAG (CRAG) system. "
                "The previous query failed to retrieve sufficient high-quality evidence from the knowledge base.\n"
                "Reformulate the query into a more specific, keyword-dense search query. "
                "Return ONLY the reformulated query text, nothing else."
            )
            messages = [
                SystemMessage(content=system_prompt),
                HumanMessage(content=f"Original Query: {query}"),
            ]
            response = llm.invoke(messages)
            corrected = response.content.strip().strip('"\'')
            if corrected and len(corrected) > 5:
                return corrected
        except Exception:
            pass
        return query


class ReasoningSubgraph:
    """Helper performing modality-specific vision and tabular context enhancement."""

    def reason(self, query: str, context: str, modalities: List[str]) -> str:
        llm = get_chat_model()
        insights = []
        if "tables" in modalities:
            try:
                prompt = (
                    f"Analyze the following document context specifically focusing on tables and quantitative metrics.\n"
                    f"Context: {context[:3000]}\n"
                    f"Question: {query}\n"
                    f"Extract exact numbers, headers, and row comparisons relevant to answering the question concisely."
                )
                res = llm.invoke([HumanMessage(content=prompt)])
                if res.content.strip():
                    insights.append(f"### Tabular Analysis\n{res.content.strip()}")
            except Exception:
                pass

        if "images" in modalities:
            try:
                prompt = (
                    f"Analyze the following figure/chart captions and visual annotations in the context.\n"
                    f"Context: {context[:3000]}\n"
                    f"Question: {query}\n"
                    f"Provide the key visual takeaways and structural relations shown."
                )
                res = llm.invoke([HumanMessage(content=prompt)])
                if res.content.strip():
                    insights.append(f"### Visual & Diagram Insights\n{res.content.strip()}")
            except Exception:
                pass

        if insights:
            return context + "\n\n" + "\n\n".join(insights)
        return context


def hierarchical_retrieval(state: QueryState) -> QueryState:
    """Retrieve evidence from ChromaDB using subqueries."""
    project_id = state.get("project_id", "default")
    subqueries = state.get("subqueries", [state.get("query", "")])
    top_k = state.get("top_k", 4)
    mentioned_docs = state.get("mentioned_documents", [])
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    all_evidence = []
    chroma = ChromaStore()

    for sq in subqueries:
        try:
            results = chroma.query(project_id=project_id, query_text=sq, top_k=top_k)
            for doc in results:
                evidence = {
                    "content": doc.content,
                    "source": doc.metadata.get("source", "unknown"),
                    "page": doc.metadata.get("page", 0),
                    "score": doc.metadata.get("score", 0.0),
                    "metadata": doc.metadata,
                }
                # Filter by mentioned documents if specified
                if mentioned_docs:
                    src = evidence["source"].lower()
                    if any(m.lower() in src for m in mentioned_docs):
                        all_evidence.append(evidence)
                else:
                    all_evidence.append(evidence)
        except Exception as e:
            logger.warning(f"Chroma retrieval failed for subquery '{sq}': {e}")
            warnings.append(f"Retrieval error for '{sq}': {e}")
            degraded = True

    # Deduplicate by content
    seen = set()
    unique_evidence = []
    for ev in all_evidence:
        key = ev["content"][:200]
        if key not in seen:
            seen.add(key)
            unique_evidence.append(ev)

    return {
        **state,
        "retrieved_evidence": unique_evidence,
        "warnings": warnings,
        "degraded_state": degraded,
    }


def reranking(state: QueryState) -> QueryState:
    """Rerank retrieved evidence using BGE cross-encoder."""
    query = state.get("query", "")
    evidence = state.get("retrieved_evidence", [])
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    if not evidence:
        return {**state, "reranked_evidence": []}

    try:
        reranker = BGEReranker.get_instance()
        reranked = reranker.rerank(query=query, candidates=evidence, top_k=len(evidence))

        for ev in reranked:
            if "rerank_score" not in ev and "reranker_score" in ev:
                ev["rerank_score"] = ev["reranker_score"]

        return {**state, "reranked_evidence": reranked}
    except Exception as e:
        logger.warning(f"BGEReranker failed: {e}. Falling back to vector similarity scores.")
        warnings.append(f"Reranking failed: {e}")
        # Fallback: sort by original score
        sorted_ev = sorted(evidence, key=lambda x: x.get("score", 0), reverse=True)
        for ev in sorted_ev:
            if "rerank_score" not in ev:
                ev["rerank_score"] = ev.get("score", 0.0)
        return {**state, "reranked_evidence": sorted_ev, "warnings": warnings, "degraded_state": True}


def crag(state: QueryState) -> QueryState:
    """Corrective RAG: evaluate evidence quality and decide if re-retrieval is needed."""
    evidence = state.get("reranked_evidence") or state.get("retrieved_evidence", [])
    retry_count = state.get("retry_count", 0)

    # Always increment retry_count to prevent infinite loops
    new_retry = retry_count + 1

    if not evidence:
        return {**state, "retry_count": new_retry}

    # Check average score
    scores = [e.get("rerank_score", e.get("score", 0.0)) for e in evidence[:3]]
    avg_score = sum(scores) / max(1, len(scores))

    if avg_score < 0.3:
        # Try query correction
        try:
            corrector = QueryCorrectionSubgraph()
            corrected = corrector.correct(state.get("query", ""))
            if corrected and corrected != state.get("query"):
                return {**state, "query": corrected, "retry_count": new_retry}
        except Exception as e:
            logger.warning(f"CRAG query correction failed: {e}")
            warnings = list(state.get("warnings", []))
            warnings.append(f"CRAG correction failed: {e}")
            return {**state, "retry_count": new_retry, "warnings": warnings}

    return {**state, "retry_count": new_retry}


def context_assembly(state: QueryState) -> QueryState:
    """Assemble evidence into a formatted context string."""
    evidence = state.get("reranked_evidence") or state.get("retrieved_evidence", [])

    if not evidence:
        return {**state, "context": "No relevant context found in uploaded documents."}

    context_parts = []
    for i, ev in enumerate(evidence[:6], 1):
        source = ev.get("source", "unknown")
        page = ev.get("page", "?")
        content = ev.get("content", "")
        context_parts.append(f"[Source {i}: {source}, p.{page}]\n{content}")

    context = "\n\n".join(context_parts)
    return {**state, "context": context}


def multimodal_reasoning(state: QueryState) -> QueryState:
    """Apply modality-specific reasoning if tables or images are involved."""
    modalities = state.get("modalities", ["text"])

    if "tables" in modalities or "images" in modalities:
        try:
            reasoner = ReasoningSubgraph()
            enhanced_context = reasoner.reason(
                query=state.get("query", ""),
                context=state.get("context", ""),
                modalities=modalities,
            )
            if enhanced_context:
                return {**state, "context": enhanced_context}
        except Exception as e:
            logger.warning(f"Multimodal reasoning failed: {e}")
            warnings = list(state.get("warnings", []))
            warnings.append(f"Multimodal reasoning failed: {e}")
            return {**state, "warnings": warnings, "degraded_state": True}

    return state


def answer_generation(state: QueryState) -> QueryState:
    """Call LangChain chat model to generate grounded answer."""
    llm = get_chat_model()
    messages: List[Any] = []

    system_prompt = (
        "You are Slate — an AI workspace for understanding, exploring, and working with information. "
        "Answer the user's question using ONLY the provided context. "
        "Every factual claim must cite its source (e.g., [doc.pdf, p.1]). "
        "If the context does not contain enough information to answer, state clearly that "
        "the uploaded documents do not contain the answer."
    )
    messages.append(SystemMessage(content=system_prompt))

    # Add conversation history
    for prev in state.get("conversation_history", []):
        role = prev.get("role", "user")
        content = prev.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role == "assistant":
            messages.append(AIMessage(content=content))

    # Add current query with context
    context = state.get("context", "")
    query = state.get("query", "")
    user_msg = f"Context:\n{context}\n\nQuestion: {query}"
    messages.append(HumanMessage(content=user_msg))

    try:
        result = llm.invoke(messages)
        answer = result.content
    except Exception as e:
        answer = f"Error generating answer: {str(e)}"

    return {**state, "answer": answer}


def verification(state: QueryState) -> QueryState:
    """Grade the answer quality using LLM-as-judge."""
    if not state.get("grade_response", True):
        return {**state, "verified": True, "grade": {"score": 1.0, "passed": True, "feedback": "Grading skipped."}}

    try:
        grader = LLMGrader()
        grade_result = grader.grade(
            question=state.get("query", ""),
            context=state.get("context", ""),
            answer=state.get("answer", ""),
        )
        return {
            **state,
            "verified": True,
            "grade": {
                "score": grade_result.score,
                "passed": grade_result.passed,
                "feedback": grade_result.feedback,
                "criteria": grade_result.criteria,
            },
        }
    except Exception as e:
        logger.warning(f"Verification grader failed: {e}")
        warnings = list(state.get("warnings", []))
        warnings.append(f"Verification grading failed: {e}")
        return {
            **state,
            "verified": True,
            "grade": {"score": 0.5, "passed": True, "feedback": f"Grading unavailable: {e}"},
            "warnings": warnings,
            "degraded_state": True,
        }


def citation_builder(state: QueryState) -> QueryState:
    """Extract and structure citations from evidence."""
    evidence = state.get("reranked_evidence") or state.get("retrieved_evidence", [])
    citations = []

    for ev in evidence[:6]:
        citations.append({
            "source": ev.get("source", "unknown"),
            "page": ev.get("page", 0),
            "content": ev.get("content", "")[:500],
            "score": ev.get("rerank_score", ev.get("score", 0.0)),
        })

    return {**state, "citations": citations}


# ============================================================================
# ReAct Loop Node Implementations
# ============================================================================

def agent_reasoning(state: QueryState) -> QueryState:
    """Evaluate current scratchpad and decide next action (tool invocation or synthesis)."""
    iterations = state.get("react_iterations", 0)
    query = state.get("query", "")
    modalities = state.get("modalities", ["text"])
    scratchpad = state.get("scratchpad", [])
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    # Bounded ReAct hard guardrail: max 3 iterations
    if iterations >= 3:
        logger.info(f"ReAct agent reached maximum iterations ({iterations}/3). Routing to synthesis.")
        return {
            **state,
            "next_action": "synthesize",
            "tool_call": None,
        }

    # Format previous scratchpad steps for the LLM
    if scratchpad:
        steps = []
        for s in scratchpad:
            steps.append(
                f"Iteration {s.get('iteration')}:\n"
                f"Thought: {s.get('thought', '')}\n"
                f"Tool: {s.get('tool_name')}({json.dumps(s.get('tool_args', {}))})\n"
                f"Observation: {s.get('observation', '')[:400]}"
            )
        scratchpad_text = "\n\n".join(steps)
    else:
        scratchpad_text = "None yet (initial iteration)."

    system_prompt = (
        "You are the reasoning core of Slate's ReAct agent.\n"
        "Your task is to answer the user query by deciding whether to invoke a tool or synthesize the final answer.\n"
        "You have a hard maximum of 3 tool iterations.\n\n"
        "Available tools:\n"
        "1. search_text_chunks(query: str, top_k: int) - Semantic dense search over document text with BGE reranking.\n"
        "2. query_table_sql(sql_query: str) - Read-only SQL query against structured tabular data in SQLite.\n"
        "3. search_figures(query: str) - Search image and diagram captions, visual metadata.\n\n"
        "Respond with a JSON object in this exact format:\n"
        "{\n"
        '  "thought": "Your reasoning about what to search or whether you have enough info",\n'
        '  "action": "tool" | "synthesize",\n'
        '  "tool_name": "search_text_chunks" | "query_table_sql" | "search_figures",\n'
        '  "tool_args": {"query": "..."}\n'
        "}\n"
        "If action is 'synthesize', omit tool_name and tool_args."
    )

    prompt = (
        f"User Query: {query}\n"
        f"Modalities Needed: {modalities}\n"
        f"Iteration: {iterations} of 3\n"
        f"Prior Steps & Observations:\n{scratchpad_text}\n\n"
        "What is your next action? Respond in JSON only."
    )

    llm = get_chat_model()
    action = "synthesize"
    thought = ""
    tool_call = None

    try:
        res = llm.invoke([SystemMessage(content=system_prompt), HumanMessage(content=prompt)])
        content = res.content if hasattr(res, "content") else str(res)

        # Attempt to parse JSON from response
        json_match = re.search(r"\{.*\}", content, re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            action = parsed.get("action", "synthesize")
            thought = parsed.get("thought", "")
            t_name = parsed.get("tool_name")
            t_args = parsed.get("tool_args", {})
            if action == "tool" and t_name:
                tool_call = {"name": t_name, "args": t_args, "thought": thought}
        else:
            raise ValueError("No JSON found in LLM output")
    except Exception as e:
        # Deterministic fallback when LLM is offline or does not output JSON
        logger.debug(f"LLM ReAct reasoning fallback triggered ({e}). Using deterministic routing.")
        if iterations == 0:
            action = "tool"
            if "tables" in modalities:
                tool_call = {
                    "name": "query_table_sql",
                    "args": {"sql_query": "SELECT * FROM sqlite_master WHERE type='table';"},
                    "thought": "Querying available tables in SQLite.",
                }
            elif "images" in modalities:
                tool_call = {
                    "name": "search_figures",
                    "args": {"query": query},
                    "thought": "Searching for relevant diagrams and visual captions.",
                }
            else:
                tool_call = {
                    "name": "search_text_chunks",
                    "args": {"query": query, "top_k": state.get("top_k", 4)},
                    "thought": "Searching for relevant text chunks in documents.",
                }
        else:
            action = "synthesize"
            thought = "Evidence collected; synthesizing answer."

    return {
        **state,
        "next_action": action if (action == "tool" and tool_call) else "synthesize",
        "tool_call": tool_call if action == "tool" else None,
        "warnings": warnings,
        "degraded_state": degraded,
    }


def execute_tool_node(state: QueryState) -> QueryState:
    """Execute the selected tool and update scratchpad and evidence."""
    project_id = state.get("project_id", "default")
    iterations = state.get("react_iterations", 0) + 1
    tool_call = state.get("tool_call") or {}
    tool_name = tool_call.get("name") or tool_call.get("tool_name", "search_text_chunks")
    tool_args = tool_call.get("args") or tool_call.get("tool_args", {})
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    # Ensure project_id is passed if not provided in tool_args
    if isinstance(tool_args, dict) and "project_id" not in tool_args:
        tool_args["project_id"] = project_id

    # Create project-bound tools
    tools = {t.name: t for t in create_react_tools(project_id=project_id)}

    try:
        if tool_name in tools:
            tool_output = tools[tool_name].invoke(tool_args)
        elif tool_name == "search_text_chunks":
            tool_output = search_text_chunks.invoke(tool_args)
        elif tool_name == "query_table_sql":
            tool_output = query_table_sql.invoke(tool_args)
        elif tool_name == "search_figures":
            tool_output = search_figures.invoke(tool_args)
        else:
            tool_output = f"Error: Tool '{tool_name}' is not recognized. Available tools: {list(tools.keys())}"
    except Exception as e:
        logger.warning(f"Tool execution failed for '{tool_name}' with args {tool_args}: {e}")
        warnings.append(f"Tool '{tool_name}' execution failed: {e}")
        tool_output = f"Tool execution error: {e}"
        degraded = True

    observation_str = str(tool_output)
    scratchpad_entry = {
        "iteration": iterations,
        "thought": tool_call.get("thought", ""),
        "tool_name": tool_name,
        "tool_args": tool_args,
        "observation": observation_str,
    }
    scratchpad = list(state.get("scratchpad", [])) + [scratchpad_entry]

    # Accumulate structured evidence for verification and citations
    evidence = list(state.get("retrieved_evidence", []))
    if tool_name == "search_text_chunks":
        pattern = r"\[Chunk \d+ \| Source: (.*?) \(p\. (.*?)\) \| Relevance: ([\d\.]+)\]\n(.*?)(?=\n\[Chunk \d+|\Z)"
        matches = list(re.finditer(pattern, observation_str, re.DOTALL))
        for m in matches:
            src = m.group(1).strip()
            page_str = m.group(2).strip()
            page = int(page_str) if page_str.isdigit() else 0
            rel_score = float(m.group(3))
            cnt = m.group(4).strip()
            evidence.append({
                "source": src,
                "page": page,
                "content": cnt,
                "score": rel_score,
                "rerank_score": rel_score,
            })
    elif tool_name == "query_table_sql":
        evidence.append({
            "source": "sqlite:table_store",
            "page": 0,
            "content": f"SQL Result ({tool_args.get('sql_query', '')}):\n{observation_str[:800]}",
            "score": 1.0,
            "rerank_score": 1.0,
        })
    elif tool_name == "search_figures":
        evidence.append({
            "source": "image_store",
            "page": 0,
            "content": f"Figure Result ({tool_args.get('query', '')}):\n{observation_str[:800]}",
            "score": 1.0,
            "rerank_score": 1.0,
        })

    return {
        **state,
        "react_iterations": iterations,
        "scratchpad": scratchpad,
        "retrieved_evidence": evidence,
        "tool_call": None,
        "warnings": warnings,
        "degraded_state": degraded,
    }


def react_synthesize(state: QueryState) -> QueryState:
    """Synthesize the final answer from accumulated scratchpad observations and evidence."""
    query = state.get("query", "")
    scratchpad = state.get("scratchpad", [])
    evidence = state.get("retrieved_evidence", [])
    warnings = list(state.get("warnings", []))
    degraded = state.get("degraded_state", False)

    context_sections = []
    if scratchpad:
        obs_lines = []
        for step in scratchpad:
            obs_lines.append(f"Step {step.get('iteration', 1)} [{step.get('tool_name', 'tool')}]:\n{step.get('observation', '')}")
        context_sections.append("=== Tool Observations ===\n" + "\n\n".join(obs_lines))

    if evidence:
        ev_lines = []
        for i, ev in enumerate(evidence[:6], 1):
            src = ev.get("source", "unknown")
            page = ev.get("page", 0)
            cnt = ev.get("content", "")
            ev_lines.append(f"[Source {i}: {src}, p.{page}]\n{cnt}")
        context_sections.append("=== Retrieved Evidence ===\n" + "\n\n".join(ev_lines))

    context = "\n\n".join(context_sections) if context_sections else "No tool observations or evidence collected."

    llm = get_chat_model()
    messages: List[Any] = []
    system_prompt = (
        "You are Slate — an AI workspace for understanding and exploring documents. "
        "Synthesize a clear, direct, and evidence-grounded answer to the user's question using ONLY the provided tool observations and context. "
        "Cite specific sources, page numbers, table rows, or figure details where appropriate. "
        "If the observations do not contain enough information to answer, state clearly what could not be found."
    )
    messages.append(SystemMessage(content=system_prompt))

    for prev in state.get("conversation_history", []):
        role = prev.get("role", "user")
        content = prev.get("content", "")
        if role == "user":
            messages.append(HumanMessage(content=content))
        elif role in ("ai", "assistant"):
            messages.append(AIMessage(content=content))

    user_msg = f"Context & Observations:\n{context}\n\nQuestion: {query}"
    messages.append(HumanMessage(content=user_msg))

    try:
        result = llm.invoke(messages)
        answer = result.content
    except Exception as e:
        logger.warning(f"Synthesis LLM invocation failed: {e}")
        warnings.append(f"Synthesis LLM failed: {e}")
        answer = f"Error generating answer: {str(e)}"
        degraded = True

    return {
        **state,
        "context": context,
        "answer": answer,
        "warnings": warnings,
        "degraded_state": degraded,
    }


# ============================================================================
# Conditional Edges
# ============================================================================

def should_continue_complexity(state: QueryState) -> Literal["simple", "complex"]:
    """Conditional edge routing simple queries to fast path and complex queries to ReAct loop."""
    return "complex" if state.get("complexity") == "complex" else "simple"


def should_continue_react(state: QueryState) -> Literal["execute_tool", "synthesize"]:
    """Conditional edge determining whether to continue the ReAct loop or synthesize."""
    iterations = state.get("react_iterations", 0)
    if iterations >= 3:
        return "synthesize"
    next_action = state.get("next_action", "synthesize")
    if next_action == "tool" and state.get("tool_call"):
        return "execute_tool"
    return "synthesize"


def should_continue_crag(state: QueryState) -> Literal["sufficient", "insufficient"]:
    evidence = state.get("reranked_evidence") or state.get("retrieved_evidence", [])
    retry_count = state.get("retry_count", 0)

    if retry_count > 1:
        return "sufficient"

    if not evidence:
        return "insufficient"

    scores = [e.get("rerank_score", e.get("score", 0.0)) for e in evidence[:3]]
    avg = sum(scores) / max(1, len(scores))

    if avg < 0.3:
        return "insufficient"

    return "sufficient"


# ============================================================================
# Graph Builder
# ============================================================================

def build_query_graph() -> StateGraph:
    """Build the Hybrid Router-ReAct QueryGraph state machine."""
    graph = StateGraph(QueryState)

    # Classification and entry nodes
    graph.add_node("load_project", load_project)
    graph.add_node("resolve_document_mentions", resolve_document_mentions)
    graph.add_node("query_understanding", query_understanding)
    graph.add_node("determine_complexity", determine_complexity)

    # Fast Path nodes
    graph.add_node("hierarchical_retrieval", hierarchical_retrieval)
    graph.add_node("reranking", reranking)
    graph.add_node("crag", crag)
    graph.add_node("context_assembly", context_assembly)
    graph.add_node("multimodal_reasoning", multimodal_reasoning)
    graph.add_node("answer_generation", answer_generation)

    # Bounded ReAct Loop nodes
    graph.add_node("agent_reasoning", agent_reasoning)
    graph.add_node("execute_tool_node", execute_tool_node)
    graph.add_node("react_synthesize", react_synthesize)

    # Convergence nodes
    graph.add_node("verification", verification)
    graph.add_node("citation_builder", citation_builder)

    # Set entry point
    graph.set_entry_point("load_project")

    # Linear classification edges
    graph.add_edge("load_project", "resolve_document_mentions")
    graph.add_edge("resolve_document_mentions", "query_understanding")
    graph.add_edge("query_understanding", "determine_complexity")

    # Conditional router: Simple -> Fast Path, Complex -> ReAct Loop
    graph.add_conditional_edges(
        "determine_complexity",
        should_continue_complexity,
        {
            "simple": "hierarchical_retrieval",
            "complex": "agent_reasoning",
        },
    )

    # Fast Path flow
    graph.add_edge("hierarchical_retrieval", "reranking")
    graph.add_edge("reranking", "crag")
    graph.add_conditional_edges(
        "crag",
        should_continue_crag,
        {
            "sufficient": "context_assembly",
            "insufficient": "hierarchical_retrieval",
        },
    )
    graph.add_edge("context_assembly", "multimodal_reasoning")
    graph.add_edge("multimodal_reasoning", "answer_generation")
    graph.add_edge("answer_generation", "verification")

    # ReAct Loop flow
    graph.add_conditional_edges(
        "agent_reasoning",
        should_continue_react,
        {
            "execute_tool": "execute_tool_node",
            "synthesize": "react_synthesize",
        },
    )
    graph.add_edge("execute_tool_node", "agent_reasoning")
    graph.add_edge("react_synthesize", "verification")

    # Final verification & citations
    graph.add_edge("verification", "citation_builder")
    graph.add_edge("citation_builder", END)

    return graph


# ============================================================================
# QueryGraph Class
# ============================================================================

class QueryGraph:
    """High-level interface for executing the hybrid query graph."""

    def __init__(self):
        self.graph = build_query_graph()
        self.runnable = self.graph.compile()

    def answer_query(
        self,
        project_id: str,
        query: str,
        top_k: Optional[int] = None,
        grade_response: bool = True,
        chat_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        cid = chat_id or f"chat_{uuid.uuid4().hex[:8]}"

        initial_state: QueryState = {
            "project_id": project_id,
            "query": query,
            "chat_id": cid,
            "top_k": top_k or settings.TOP_K,
            "grade_response": grade_response,
            "warnings": [],
            "degraded_state": False,
        }

        final_state = self.runnable.invoke(initial_state)

        answer = final_state.get("answer", "No answer generated.")
        citations = final_state.get("citations", [])
        grade_dict = final_state.get("grade")
        warnings = list(final_state.get("warnings", []))
        degraded = final_state.get("degraded_state", False)

        # Persist conversation
        if cid:
            try:
                chat_store = ChatStore()
                chat_store.add_message(cid, project_id, "user", query)
                chat_store.add_message(cid, project_id, "assistant", answer, citations=citations, grade=grade_dict)
            except Exception as e:
                logger.warning(f"Failed to persist chat message: {e}")
                warnings.append(f"Failed to persist chat message: {e}")

        # Grade with LLM grader if requested
        if grade_response and not grade_dict:
            try:
                grader = LLMGrader()
                gr = grader.grade(
                    question=query,
                    context=final_state.get("context", ""),
                    answer=answer,
                )
                grade_dict = {
                    "score": gr.score,
                    "passed": gr.passed,
                    "feedback": gr.feedback,
                    "criteria": gr.criteria,
                }
            except Exception as e:
                logger.warning(f"Post-run LLM grading failed: {e}")
                warnings.append(f"Post-run grading failed: {e}")
                grade_dict = {"score": 0.5, "passed": True, "feedback": f"Grading unavailable: {e}"}
                degraded = True

        ev_list = final_state.get("reranked_evidence") or final_state.get("retrieved_evidence", [])
        return {
            "project_id": project_id,
            "chat_id": cid,
            "answer": answer,
            "citations": citations,
            "context": final_state.get("context", ""),
            "retrieved_evidence": [e.get("content", "") for e in ev_list if e.get("content")],
            "routing": {
                "intent": final_state.get("intent", "factual"),
                "modalities": final_state.get("modalities", ["text"]),
                "complexity": final_state.get("complexity", "simple"),
                "subqueries": final_state.get("subqueries", [query]),
            },
            "react_iterations": final_state.get("react_iterations", 0),
            "scratchpad": final_state.get("scratchpad", []),
            "grade": grade_dict,
            "warnings": warnings,
            "degraded_state": degraded,
        }
