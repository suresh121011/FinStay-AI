"""FinStay AI — Agentic RAG Chatbot for Finance & Hospitality.

Main Chainlit application entry point.
Run with: chainlit run app.py
"""

import os
import sys
import logging
from pathlib import Path

import chainlit as cl
from langchain_core.documents import Document

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent))

import config
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_store import BM25Store
from src.retrieval.hybrid_retriever import HybridRetriever
from src.retrieval.graph_retriever import GraphRetriever
from src.retrieval.reranker import rerank
from src.rag.adaptive_rag import classify_query, RAGStrategy
from src.rag.corrective_rag import corrective_retrieve
from src.rag.self_rag import check_answer_grounding, build_self_rag_prompt
from src.rag.graph_rag import graph_enhanced_retrieval, build_graph_rag_prompt
from src.agents.guardrails_agent import apply_guardrails
from src.agents.finance_agent import get_finance_prompt, format_financial_data
from src.agents.hotel_agent import get_hotel_prompt, format_hotel_data
from src.agents.cross_domain_agent import get_cross_domain_prompt, format_cross_domain_data
from src.agents.analyst_agent import get_analyst_prompt
from src.evaluation.evaluator import evaluate_response
from src.knowledge_graph.graph_builder import KnowledgeGraphBuilder
from src.ingestion.loader import load_all_domains
from src.ingestion.chunker import chunk_documents
from src.ingestion.preprocessor import preprocess_documents

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global state
vector_store: VectorStore | None = None
bm25_store: BM25Store | None = None
hybrid_retriever: HybridRetriever | None = None
graph_retriever: GraphRetriever | None = None
llm_fn = None


def get_llm_function():
    """Initialize and return the LLM function based on configuration."""
    if config.LLM_PROVIDER == "groq" and config.GROQ_API_KEY:
        try:
            from langchain_groq import ChatGroq
            llm = ChatGroq(
                model=config.LLM_MODEL,
                api_key=config.GROQ_API_KEY,
                temperature=0.1,
                max_tokens=2048,
            )
            def groq_fn(prompt: str) -> str:
                response = llm.invoke(prompt)
                return response.content
            return groq_fn
        except Exception as e:
            logger.warning(f"Failed to initialize Groq LLM: {e}")
    elif config.LLM_PROVIDER == "ollama":
        try:
            from langchain_community.llms import Ollama
            llm = Ollama(model=config.LLM_MODEL, base_url=config.OLLAMA_BASE_URL)
            def ollama_fn(prompt: str) -> str:
                return llm.invoke(prompt)
            return ollama_fn
        except Exception as e:
            logger.warning(f"Failed to initialize Ollama LLM: {e}")

    logger.warning("No LLM available — using context-only mode")
    return None


def initialize_system():
    """Initialize all RAG components."""
    global vector_store, bm25_store, hybrid_retriever, graph_retriever, llm_fn

    logger.info("Initializing FinStay AI system...")

    # Initialize vector store
    vector_store = VectorStore()
    bm25_store = BM25Store()

    # Check if data is already ingested
    stats = vector_store.get_stats()
    total_indexed = sum(stats.values())

    if total_indexed == 0:
        logger.info("No data found in vector store. Running ingestion...")
        _run_ingestion()
    else:
        logger.info(f"Found {total_indexed} documents in vector store: {stats}")
        # Still need to build BM25 index (it's in-memory)
        _build_bm25_index()

    hybrid_retriever = HybridRetriever(vector_store, bm25_store)

    # Load knowledge graph
    graph_retriever = GraphRetriever()
    graph_path = config.ROOT_DIR / "knowledge_graph.json"
    if graph_path.exists():
        builder = KnowledgeGraphBuilder()
        graph = builder.load_graph(graph_path)
        graph_retriever.set_graph(graph)
        logger.info(f"Knowledge graph loaded: {graph.number_of_nodes()} nodes")
    else:
        logger.info("No knowledge graph found. Building...")
        _build_knowledge_graph()

    # Initialize LLM
    llm_fn = get_llm_function()
    if llm_fn:
        logger.info(f"LLM initialized: {config.LLM_PROVIDER}/{config.LLM_MODEL}")
    else:
        logger.info("Running in context-only mode (no LLM)")

    logger.info("FinStay AI system initialized successfully!")


def _run_ingestion():
    """Run the data ingestion pipeline."""
    global vector_store, bm25_store

    all_docs = load_all_domains(config.DATA_DIR)
    for domain, docs in all_docs.items():
        docs = preprocess_documents(docs)
        chunks = chunk_documents(docs)
        vector_store.add_documents(chunks, domain)
        bm25_store.add_documents(chunks, domain)
        logger.info(f"Ingested {domain}: {len(chunks)} chunks")


def _build_bm25_index():
    """Rebuild BM25 index from data files (BM25 is in-memory only)."""
    global bm25_store

    all_docs = load_all_domains(config.DATA_DIR)
    for domain, docs in all_docs.items():
        docs = preprocess_documents(docs)
        chunks = chunk_documents(docs)
        bm25_store.add_documents(chunks, domain)


def _build_knowledge_graph():
    """Build knowledge graph from documents."""
    global graph_retriever

    all_docs = load_all_domains(config.DATA_DIR)
    all_chunks = []
    for domain, docs in all_docs.items():
        docs = preprocess_documents(docs)
        chunks = chunk_documents(docs)
        all_chunks.extend(chunks)

    builder = KnowledgeGraphBuilder()
    graph = builder.build_from_documents(all_chunks)
    builder.save_graph(config.ROOT_DIR / "knowledge_graph.json")
    graph_retriever.set_graph(graph)


def process_query(query: str) -> dict:
    """Process a query through the full agentic RAG pipeline."""
    pipeline_steps = []

    # Step 1: Classify query
    classification = classify_query(query)
    domain = classification["domain"]
    strategy = classification["strategy"]
    pipeline_steps.append(
        f"Classified → Domain: **{domain}** | Strategy: **{strategy.value}** | "
        f"Reason: {classification['reasoning']}"
    )

    # Step 2: Guardrails pre-check
    pre_guard = apply_guardrails(query, "")
    if pre_guard.get("blocked"):
        return {
            "answer": pre_guard["safe_response"],
            "pipeline": pipeline_steps + ["BLOCKED by guardrails"],
            "domain": domain,
            "strategy": strategy.value,
            "metrics": {},
        }

    # Step 3: Retrieve
    search_domain = domain if domain not in ("general", "cross_domain") else None
    documents = hybrid_retriever.search(query, domain=search_domain, top_k=8)

    # For cross-domain, also search both domains individually
    if domain == "cross_domain":
        fin_docs = hybrid_retriever.search(query, domain="finance", top_k=4)
        hotel_docs = hybrid_retriever.search(query, domain="hotel", top_k=4)
        cross_docs = hybrid_retriever.search(query, domain="cross_domain", top_k=4)
        documents = _deduplicate_docs(fin_docs + hotel_docs + cross_docs + documents)

    pipeline_steps.append(f"Retrieved **{len(documents)}** documents (hybrid search)")

    # Step 4: Apply strategy-specific processing
    if strategy in (RAGStrategy.CORRECTIVE, RAGStrategy.FULL_PIPELINE):
        documents, crag_meta = corrective_retrieve(
            query, documents,
            retriever_fn=lambda q: hybrid_retriever.search(q, top_k=5),
        )
        pipeline_steps.append(
            f"CRAG: {crag_meta['grades']} | Actions: {crag_meta['corrective_actions']}"
        )

    if strategy in (RAGStrategy.GRAPH_ENHANCED, RAGStrategy.FULL_PIPELINE):
        documents = graph_enhanced_retrieval(
            query, documents, graph_retriever, top_k=3
        )
        pipeline_steps.append("Graph RAG: Enhanced with knowledge graph context")

    # Step 5: Rerank
    regular_docs = [d for d in documents if d.metadata.get("retrieval_method") != "graph"]
    graph_docs = [d for d in documents if d.metadata.get("retrieval_method") in ("graph", "graph_entity_lookup")]

    if regular_docs:
        reranked = rerank(query, regular_docs, top_k=5)
    else:
        reranked = regular_docs
    documents = reranked + graph_docs
    pipeline_steps.append(f"Reranked → **{len(documents)}** final documents")

    # Step 6: Generate answer
    if llm_fn:
        prompt = _build_domain_prompt(query, documents, domain, classification)
        answer = llm_fn(prompt)
        pipeline_steps.append("Generated answer using LLM")

        # Step 7: Self-RAG reflection (for appropriate strategies)
        if strategy in (RAGStrategy.SELF_RAG, RAGStrategy.FULL_PIPELINE):
            grounding = check_answer_grounding(answer, documents)
            pipeline_steps.append(
                f"Self-reflection: grounding score = **{grounding['grounding_score']:.1%}**"
            )

            if grounding["needs_regeneration"]:
                prompt = build_self_rag_prompt(
                    query, documents,
                    previous_answer=answer,
                    grounding_result=grounding,
                )
                answer = llm_fn(prompt)
                pipeline_steps.append("Regenerated with improved grounding")
    else:
        answer = _context_only_answer(query, documents)
        pipeline_steps.append("Generated context-based answer (no LLM)")

    # Step 8: Final guardrails
    guard_result = apply_guardrails(query, answer)
    if guard_result.get("blocked"):
        answer = guard_result["safe_response"]
    if guard_result.get("warnings"):
        pipeline_steps.append(f"Guardrails warnings: {guard_result['warnings']}")

    # Step 9: Evaluate
    metrics = evaluate_response(query, answer, documents)
    pipeline_steps.append(
        f"Evaluation: overall=**{metrics['overall']:.1%}** | "
        f"faithfulness={metrics['faithfulness']:.1%} | "
        f"relevance={metrics['answer_relevance']:.1%}"
    )

    return {
        "answer": answer,
        "pipeline": pipeline_steps,
        "domain": domain,
        "strategy": strategy.value,
        "num_docs": len(documents),
        "metrics": metrics,
        "sources": [
            {
                "filename": d.metadata.get("filename", "unknown"),
                "domain": d.metadata.get("domain", "unknown"),
                "method": d.metadata.get("retrieval_method", "unknown"),
            }
            for d in documents[:5]
        ],
    }


def _build_domain_prompt(
    query: str, documents: list, domain: str, classification: dict
) -> str:
    """Build domain-specific prompt based on classification."""
    if domain == "finance":
        context = format_financial_data(documents)
        return get_finance_prompt(query, context)
    elif domain == "hotel":
        context = format_hotel_data(documents)
        return get_hotel_prompt(query, context)
    elif domain == "cross_domain":
        context = format_cross_domain_data(documents)
        return get_cross_domain_prompt(query, context)
    else:
        # Use analyst for complex or general queries
        sub_queries = classification.get("sub_queries", [])
        context = "\n\n---\n\n".join(
            f"[{d.metadata.get('filename', '?')}]\n{d.page_content}"
            for d in documents
        )
        return get_analyst_prompt(query, context, sub_queries)


def _context_only_answer(query: str, documents: list) -> str:
    """Generate an answer using only retrieved context (no LLM)."""
    if not documents:
        return (
            "I don't have enough information in my knowledge base to answer "
            "this question. Please try a different question about Finance or "
            "Hotel industry topics."
        )

    parts = ["Based on the available documents, here are the most relevant findings:\n"]
    for i, doc in enumerate(documents[:3], 1):
        source = doc.metadata.get("filename", "unknown source")
        snippet = doc.page_content[:500]
        parts.append(f"**Source {i}: {source}**\n{snippet}\n")

    parts.append(
        "\n*Note: Connect a Groq API key (free) or Ollama for synthesized answers.*"
    )
    return "\n".join(parts)


def _deduplicate_docs(documents: list) -> list:
    """Remove duplicate documents."""
    seen = set()
    unique = []
    for doc in documents:
        key = doc.page_content[:100]
        if key not in seen:
            seen.add(key)
            unique.append(doc)
    return unique


# ============================================================
# Chainlit Event Handlers
# ============================================================

@cl.on_chat_start
async def on_chat_start():
    """Initialize the system when a new chat starts."""
    await cl.Message(
        content=(
            "# FinStay AI\n"
            "### Intelligent Agentic RAG for Finance & Hospitality\n\n"
            "Initializing system... Please wait."
        )
    ).send()

    # Initialize in background
    initialize_system()

    # Send welcome message
    welcome = (
        "System ready! I'm **FinStay AI** — your intelligent assistant for "
        "**Finance** and **Hotel/Hospitality** domains.\n\n"
        "**What I can do:**\n"
        "- Analyze SEC filings, financial reports, and market data\n"
        "- Answer questions about hotel policies, reviews, and operations\n"
        "- Provide cross-domain insights (e.g., hotel investment analysis)\n"
        "- Self-correct and validate my answers for accuracy\n\n"
        "**Try these example questions:**\n"
        "1. *What is Marriott's RevPAR and how does it compare to Hilton?*\n"
        "2. *What is the cancellation policy at Grand Horizon Hotel?*\n"
        "3. *What is the ROI of investing in hotel spa facilities?*\n"
        "4. *How do guest satisfaction scores impact hotel financial performance?*\n\n"
        "---\n"
    )

    stats = vector_store.get_stats() if vector_store else {}
    llm_status = f"{config.LLM_PROVIDER}/{config.LLM_MODEL}" if llm_fn else "Context-only (no LLM)"
    welcome += (
        f"**System Info:** Documents indexed: {sum(stats.values())} | "
        f"LLM: {llm_status}"
    )

    await cl.Message(content=welcome).send()


@cl.on_message
async def on_message(message: cl.Message):
    """Handle incoming user messages."""
    query = message.content.strip()

    if not query:
        await cl.Message(content="Please enter a question.").send()
        return

    # Show thinking indicator
    msg = cl.Message(content="")
    await msg.send()

    try:
        # Process query through the pipeline
        result = await cl.make_async(process_query)(query)

        # Build data source attribution header
        source_lines = []
        sources = result.get("sources", [])
        uses_web = any(
            s.get("method", "") in ("web_search", "internet")
            for s in sources
        )

        if uses_web:
            source_lines.append("📡 **Data Source: External Internet Access**")
            source_lines.append(
                "*This answer was supplemented with external web browsing.*"
            )
        else:
            source_lines.append(
                "📚 **Data Source: Internal RAG Knowledge Base** "
                "(uploaded documents)"
            )

        if sources:
            # List unique document names
            seen = set()
            doc_names = []
            for s in sources:
                name = s.get("filename", "unknown")
                if name not in seen:
                    seen.add(name)
                    doc_names.append(
                        f"  - `{name}` ({s.get('domain', 'unknown')} "
                        f"/ {s.get('method', 'unknown')})"
                    )
            source_lines.append("**Documents retrieved:**")
            source_lines.extend(doc_names)
        else:
            source_lines.append("*No documents were retrieved.*")

        source_lines.append("\n---\n")

        # Format the response: attribution header → answer → trace
        response_parts = source_lines + [result["answer"]]

        # Add pipeline transparency section
        response_parts.append("\n\n---\n**Pipeline Trace:**")
        for step in result["pipeline"]:
            response_parts.append(f"- {step}")

        # Add sources
        if sources:
            response_parts.append("\n**Sources Used:**")
            for src in sources:
                response_parts.append(
                    f"- {src['filename']} ({src['domain']}) via {src['method']}"
                )

        # Add metrics
        if result.get("metrics"):
            m = result["metrics"]
            response_parts.append(
                f"\n**Quality Scores:** Overall: {m.get('overall', 0):.0%} | "
                f"Faithfulness: {m.get('faithfulness', 0):.0%} | "
                f"Relevance: {m.get('answer_relevance', 0):.0%} | "
                f"Completeness: {m.get('completeness', 0):.0%}"
            )

        msg.content = "\n".join(response_parts)
        await msg.update()

    except Exception as e:
        logger.error(f"Error processing query: {e}", exc_info=True)
        msg.content = (
            f"An error occurred while processing your query. "
            f"Please try again.\n\nError: {str(e)}"
        )
        await msg.update()
