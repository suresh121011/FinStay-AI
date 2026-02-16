"""Supervisor Agent — Orchestrates the multi-agent RAG pipeline using LangGraph.

The supervisor:
1. Classifies incoming queries (domain, complexity)
2. Selects the optimal RAG strategy
3. Routes to appropriate domain agent(s)
4. Applies guardrails and quality checks
5. Returns the final answer with metadata
"""

import logging
from typing import TypedDict, Annotated, Literal
from operator import add

from langgraph.graph import StateGraph, END

from src.rag.adaptive_rag import classify_query, RAGStrategy
from src.rag.corrective_rag import corrective_retrieve
from src.rag.self_rag import check_answer_grounding, build_self_rag_prompt, self_rag_metadata
from src.rag.graph_rag import graph_enhanced_retrieval, build_graph_rag_prompt
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import rerank
from src.agents.guardrails_agent import apply_guardrails

logger = logging.getLogger(__name__)


class AgentState(TypedDict):
    """State passed between agents in the LangGraph pipeline."""
    query: str
    domain: str
    strategy: str
    sub_queries: list[str]
    documents: list  # list[Document]
    graph_context: list  # list[Document]
    answer: str
    metadata: dict
    guardrails_result: dict
    history: Annotated[list[str], add]  # Tracks pipeline steps


class SupervisorAgent:
    """Main orchestrator for the multi-agent RAG system."""

    def __init__(
        self,
        hybrid_retriever: HybridRetriever,
        graph_retriever: GraphRetriever,
        llm_fn=None,
    ):
        self.hybrid_retriever = hybrid_retriever
        self.graph_retriever = graph_retriever
        self.llm_fn = llm_fn  # Function that takes a prompt and returns a string
        self.workflow = self._build_workflow()

    def _build_workflow(self) -> StateGraph:
        """Build the LangGraph workflow."""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("classify", self._classify_node)
        workflow.add_node("retrieve", self._retrieve_node)
        workflow.add_node("correct", self._correct_node)
        workflow.add_node("graph_enhance", self._graph_enhance_node)
        workflow.add_node("rerank", self._rerank_node)
        workflow.add_node("generate", self._generate_node)
        workflow.add_node("self_reflect", self._self_reflect_node)
        workflow.add_node("guardrails", self._guardrails_node)

        # Set entry point
        workflow.set_entry_point("classify")

        # Add edges
        workflow.add_edge("classify", "retrieve")
        workflow.add_conditional_edges(
            "retrieve",
            self._route_after_retrieval,
            {
                "correct": "correct",
                "graph_enhance": "graph_enhance",
                "rerank": "rerank",
            },
        )
        workflow.add_edge("correct", "rerank")
        workflow.add_edge("graph_enhance", "rerank")
        workflow.add_edge("rerank", "generate")
        workflow.add_conditional_edges(
            "generate",
            self._route_after_generation,
            {
                "self_reflect": "self_reflect",
                "guardrails": "guardrails",
            },
        )
        workflow.add_edge("self_reflect", "generate")
        workflow.add_edge("guardrails", END)

        return workflow.compile()

    def _classify_node(self, state: AgentState) -> dict:
        """Classify the query and determine strategy."""
        classification = classify_query(state["query"])
        return {
            "domain": classification["domain"],
            "strategy": classification["strategy"].value,
            "sub_queries": classification.get("sub_queries", []),
            "metadata": {
                "classification": classification,
                "pipeline_steps": [],
            },
            "history": [f"Classified: domain={classification['domain']}, "
                       f"strategy={classification['strategy'].value}"],
        }

    def _retrieve_node(self, state: AgentState) -> dict:
        """Retrieve documents using hybrid search."""
        query = state["query"]
        domain = state["domain"] if state["domain"] != "general" else None

        # Retrieve for main query
        documents = self.hybrid_retriever.search(query, domain=domain, top_k=8)

        # If decomposed strategy, also retrieve for sub-queries
        if state["strategy"] == RAGStrategy.DECOMPOSED.value:
            for sq in state.get("sub_queries", [])[:2]:
                sub_docs = self.hybrid_retriever.search(sq, domain=domain, top_k=3)
                documents.extend(sub_docs)

        # Deduplicate
        seen = set()
        unique_docs = []
        for doc in documents:
            key = doc.page_content[:100]
            if key not in seen:
                seen.add(key)
                unique_docs.append(doc)

        return {
            "documents": unique_docs,
            "history": [f"Retrieved {len(unique_docs)} documents"],
        }

    def _route_after_retrieval(self, state: AgentState) -> str:
        """Decide next step after retrieval based on strategy."""
        strategy = state["strategy"]
        if strategy in (RAGStrategy.CORRECTIVE.value, RAGStrategy.FULL_PIPELINE.value):
            return "correct"
        elif strategy in (RAGStrategy.GRAPH_ENHANCED.value, RAGStrategy.FULL_PIPELINE.value):
            return "graph_enhance"
        else:
            return "rerank"

    def _correct_node(self, state: AgentState) -> dict:
        """Apply Corrective RAG to filter and improve documents."""
        documents = state["documents"]
        query = state["query"]

        corrected_docs, crag_meta = corrective_retrieve(
            query, documents,
            retriever_fn=lambda q: self.hybrid_retriever.search(q, top_k=5),
        )

        return {
            "documents": corrected_docs,
            "metadata": {**state.get("metadata", {}), "crag": crag_meta},
            "history": [f"CRAG: {len(documents)} → {len(corrected_docs)} documents"],
        }

    def _graph_enhance_node(self, state: AgentState) -> dict:
        """Add knowledge graph context to retrieval results."""
        documents = state["documents"]
        query = state["query"]

        enhanced = graph_enhanced_retrieval(
            query, documents, self.graph_retriever, top_k=3
        )

        graph_docs = [d for d in enhanced if d.metadata.get("retrieval_method") in ("graph", "graph_entity_lookup")]

        return {
            "documents": enhanced,
            "graph_context": graph_docs,
            "history": [f"Graph enhanced: {len(graph_docs)} graph context docs added"],
        }

    def _rerank_node(self, state: AgentState) -> dict:
        """Rerank documents using cross-encoder."""
        documents = state["documents"]
        query = state["query"]

        # Only rerank non-graph documents (graph context stays)
        regular_docs = [d for d in documents if d.metadata.get("retrieval_method") != "graph"]
        graph_docs = [d for d in documents if d.metadata.get("retrieval_method") == "graph"]

        if regular_docs:
            reranked = rerank(query, regular_docs, top_k=5)
        else:
            reranked = regular_docs

        final_docs = reranked + graph_docs

        return {
            "documents": final_docs,
            "history": [f"Reranked: top {len(reranked)} documents selected"],
        }

    def _generate_node(self, state: AgentState) -> dict:
        """Generate answer using LLM with retrieved context."""
        documents = state["documents"]
        query = state["query"]
        strategy = state["strategy"]

        # Build prompt based on strategy
        if strategy in (RAGStrategy.GRAPH_ENHANCED.value, RAGStrategy.FULL_PIPELINE.value):
            prompt = build_graph_rag_prompt(query, documents)
        else:
            prompt = build_self_rag_prompt(query, documents)

        # Generate answer
        if self.llm_fn:
            answer = self.llm_fn(prompt)
        else:
            answer = self._fallback_generate(query, documents)

        return {
            "answer": answer,
            "history": [f"Generated answer ({len(answer)} chars)"],
        }

    def _route_after_generation(self, state: AgentState) -> str:
        """Decide whether to self-reflect or go to guardrails."""
        strategy = state["strategy"]
        metadata = state.get("metadata", {})

        # Self-reflect on first generation for self-RAG and full pipeline
        if strategy in (RAGStrategy.SELF_RAG.value, RAGStrategy.FULL_PIPELINE.value):
            if not metadata.get("self_reflected"):
                return "self_reflect"

        return "guardrails"

    def _self_reflect_node(self, state: AgentState) -> dict:
        """Self-reflect on the generated answer for quality."""
        answer = state["answer"]
        documents = state["documents"]
        query = state["query"]

        grounding = check_answer_grounding(answer, documents)
        meta = state.get("metadata", {})
        meta["grounding"] = grounding
        meta["self_reflected"] = True

        if grounding["needs_regeneration"]:
            # Build improved prompt with feedback
            prompt = build_self_rag_prompt(
                query, documents,
                previous_answer=answer,
                grounding_result=grounding,
            )
            if self.llm_fn:
                answer = self.llm_fn(prompt)
            meta["regenerated"] = True

        return {
            "answer": answer,
            "metadata": meta,
            "history": [f"Self-reflection: grounding={grounding['grounding_score']:.1%}"],
        }

    def _guardrails_node(self, state: AgentState) -> dict:
        """Apply safety guardrails to the final answer."""
        answer = state["answer"]
        query = state["query"]

        guardrails_result = apply_guardrails(query, answer)

        if guardrails_result.get("blocked"):
            answer = guardrails_result.get(
                "safe_response",
                "I cannot provide an answer to this query as it falls outside "
                "my domain expertise. Please ask about Finance or Hotel topics.",
            )

        return {
            "answer": answer,
            "guardrails_result": guardrails_result,
            "history": [f"Guardrails: {'BLOCKED' if guardrails_result.get('blocked') else 'PASSED'}"],
        }

    def _fallback_generate(self, query: str, documents: list) -> str:
        """Fallback generation when no LLM is available."""
        if not documents:
            return (
                "I don't have enough information in my knowledge base to "
                "answer this question. Please try rephrasing or ask about "
                "Finance or Hotel industry topics."
            )

        context_summaries = []
        for doc in documents[:3]:
            source = doc.metadata.get("filename", "unknown source")
            snippet = doc.page_content[:300]
            context_summaries.append(f"From {source}: {snippet}...")

        return (
            f"Based on the available documents, here's what I found related "
            f"to your query:\n\n"
            + "\n\n".join(context_summaries)
            + "\n\nPlease connect an LLM (Groq or Ollama) for more detailed, "
            "synthesized answers."
        )

    async def arun(self, query: str) -> dict:
        """Run the full pipeline asynchronously."""
        initial_state: AgentState = {
            "query": query,
            "domain": "",
            "strategy": "",
            "sub_queries": [],
            "documents": [],
            "graph_context": [],
            "answer": "",
            "metadata": {},
            "guardrails_result": {},
            "history": [],
        }

        result = self.workflow.invoke(initial_state)

        return {
            "answer": result["answer"],
            "domain": result["domain"],
            "strategy": result["strategy"],
            "num_documents": len(result["documents"]),
            "pipeline": result["history"],
            "metadata": result.get("metadata", {}),
            "guardrails": result.get("guardrails_result", {}),
        }

    def run(self, query: str) -> dict:
        """Run the full pipeline synchronously."""
        initial_state: AgentState = {
            "query": query,
            "domain": "",
            "strategy": "",
            "sub_queries": [],
            "documents": [],
            "graph_context": [],
            "answer": "",
            "metadata": {},
            "guardrails_result": {},
            "history": [],
        }

        result = self.workflow.invoke(initial_state)

        return {
            "answer": result["answer"],
            "domain": result["domain"],
            "strategy": result["strategy"],
            "num_documents": len(result["documents"]),
            "pipeline": result["history"],
            "metadata": result.get("metadata", {}),
            "guardrails": result.get("guardrails_result", {}),
        }
