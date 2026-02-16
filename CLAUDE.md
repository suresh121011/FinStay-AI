# CLAUDE.md — FinStay AI: Agentic RAG for Finance & Hospitality

## Project Identity
- **Name**: FinStay AI — Domain-Specific Intelligent Agentic RAG Chatbot
- **Domains**: Finance (SEC filings, financial analysis, risk) + Hotel/Hospitality (operations, reviews, policies)
- **Goal**: Win a top-tier hackathon with the most advanced open-source RAG MVP

## Architecture Overview

```
┌──────────────────────────────────────────────────────────────────────┐
│                        FINSTAY AI — AGENTIC RAG                      │
├──────────────────────────────────────────────────────────────────────┤
│  ┌────────────┐  ┌────────────┐  ┌────────────┐  ┌──────────────┐  │
│  │  Chainlit   │  │  Domain    │  │  Analytics  │  │  Export/     │  │
│  │  Chat UI    │  │  Dashboards│  │  Panel      │  │  Reports     │  │
│  └─────┬──────┘  └─────┬──────┘  └─────┬──────┘  └──────┬───────┘  │
│        └────────────────┴──────────────┴─────────────────┘          │
│                              │                                       │
│  ┌───────────────────────────▼───────────────────────────────────┐  │
│  │              SUPERVISOR AGENT (LangGraph)                      │  │
│  │  Routes queries → selects strategy → orchestrates agents       │  │
│  └──┬──────────┬──────────┬──────────┬──────────┬───────────────┘  │
│     │          │          │          │          │                    │
│  ┌──▼──┐  ┌───▼───┐  ┌──▼──┐  ┌───▼───┐  ┌──▼──────────────┐    │
│  │Finance│  │Hotel  │  │Cross│  │Analyst│  │Guardrails Agent │    │
│  │Agent  │  │Agent  │  │Domain│ │Agent  │  │(Safety+Halluc.) │    │
│  └──┬───┘  └──┬────┘  └──┬──┘  └──┬────┘  └─────────────────┘    │
│     │         │          │         │                                │
│  ┌──▼─────────▼──────────▼─────────▼────────────────────────────┐  │
│  │              ADAPTIVE RAG ENGINE                               │  │
│  │  ┌─────────┐  ┌──────────┐  ┌────────┐  ┌───────────────┐   │  │
│  │  │Corrective│  │Self-RAG   │  │Graph   │  │Hybrid Search  │   │  │
│  │  │RAG(CRAG)│  │(Reflect)  │  │RAG     │  │(Dense+Sparse) │   │  │
│  │  └─────────┘  └──────────┘  └────────┘  └───────────────┘   │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              │                                       │
│  ┌───────────────────────────▼───────────────────────────────────┐  │
│  │              RETRIEVAL LAYER                                   │  │
│  │  ChromaDB (vectors) + BM25 (sparse) + NetworkX (graph)        │  │
│  │  all-MiniLM-L6-v2 embeddings (local, 22M params)             │  │
│  └──────────────────────────────────────────────────────────────┘  │
│                              │                                       │
│  ┌───────────────────────────▼───────────────────────────────────┐  │
│  │              DATA LAYER                                        │  │
│  │  Finance: SEC 10-K excerpts, financial reports, market FAQs   │  │
│  │  Hotel: policies, reviews, amenities, booking procedures       │  │
│  │  Cross-domain: hotel investment analysis, hospitality finance  │  │
│  └──────────────────────────────────────────────────────────────┘  │
└──────────────────────────────────────────────────────────────────────┘
```

## Tech Stack (100% Open Source & Free)

| Component | Technology | Why |
|-----------|-----------|-----|
| LLM (local) | Ollama + Mistral 7B (Q4_K_M) | Best 7B model, fits 16GB RAM |
| LLM (cloud free) | Groq API (free tier) | Fast inference, free API |
| Embeddings | all-MiniLM-L6-v2 (sentence-transformers) | 22M params, fast, good quality |
| Vector DB | ChromaDB | Embedded, zero-config, perfect for MVP |
| Sparse Search | rank_bm25 | BM25 keyword matching |
| Knowledge Graph | NetworkX + custom | Lightweight graph for entity relations |
| Agent Framework | LangGraph + LangChain | State-of-art agentic RAG orchestration |
| UI | Chainlit | Best-in-class chat UI for RAG apps |
| Reranker | cross-encoder/ms-marco-MiniLM-L-6-v2 | Fast, accurate reranking |
| Evaluation | RAGAS | RAG-specific evaluation metrics |
| Python | 3.10+ | Compatibility |

## Paid Alternatives (For Reference)
| Free Tool | Paid Alternative | Cost | Improvement |
|-----------|-----------------|------|-------------|
| Mistral 7B local | GPT-4o API | ~$5/1M tokens | Much better reasoning |
| Groq free | Anthropic Claude API | ~$3/1M tokens | Superior analysis |
| ChromaDB | Pinecone | $70/mo | Managed, scalable |
| all-MiniLM | OpenAI ada-002 | $0.10/1M tokens | Better embeddings |
| Free reranker | Cohere Rerank | $1/1K queries | Better reranking |

## Key Differentiators (Hackathon Winning Features)

1. **Adaptive RAG Strategy Selection**: Automatically picks the best RAG strategy per query
   - Simple queries → Direct retrieval
   - Complex queries → Multi-step decomposition
   - Ambiguous queries → Corrective RAG with web fallback

2. **Cross-Domain Intelligence**: Unique "Hotel Finance Analyst" that connects hotel industry data with financial analysis (e.g., "What's the ROI of upgrading amenities based on review sentiment?")

3. **Self-Correcting Pipeline**: Built-in hallucination detection + automatic retry with better retrieval

4. **Hybrid Search**: Dense (semantic) + Sparse (BM25) + Graph (entity relations) fusion

5. **Knowledge Graph**: Entity extraction and relationship mapping across documents

6. **Multi-Agent Architecture**: Specialized agents per domain with supervisor routing

7. **Guardrails**: Domain boundary enforcement, toxicity detection, PII masking

8. **Evaluation Dashboard**: Real-time RAGAS metrics (faithfulness, relevance, recall)

## Project Structure
```
srs_rag/
├── CLAUDE.md                    # This file — project brain
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
├── app.py                       # Chainlit app entry point
├── config.py                    # Global configuration
│
├── data/                        # Domain datasets
│   ├── finance/                 # Finance documents
│   │   ├── sec_filings/         # SEC 10-K excerpts
│   │   ├── financial_reports/   # Company financial summaries
│   │   └── market_faqs/         # Financial Q&A pairs
│   ├── hotel/                   # Hotel documents
│   │   ├── policies/            # Hotel policies & procedures
│   │   ├── reviews/             # Guest reviews & analysis
│   │   └── operations/          # Hotel operations docs
│   └── cross_domain/            # Cross-domain documents
│       └── hotel_finance/       # Hotel investment & financial analysis
│
├── src/                         # Source code
│   ├── __init__.py
│   ├── ingestion/               # Data ingestion pipeline
│   │   ├── __init__.py
│   │   ├── loader.py            # Document loaders (PDF, JSON, CSV, TXT)
│   │   ├── chunker.py           # Advanced chunking strategies
│   │   └── preprocessor.py      # Text cleaning & metadata extraction
│   │
│   ├── retrieval/               # Retrieval components
│   │   ├── __init__.py
│   │   ├── vector_store.py      # ChromaDB vector store
│   │   ├── bm25_store.py        # BM25 sparse retrieval
│   │   ├── hybrid_retriever.py  # Hybrid dense+sparse fusion
│   │   ├── reranker.py          # Cross-encoder reranking
│   │   └── graph_retriever.py   # Knowledge graph retrieval
│   │
│   ├── agents/                  # Multi-agent system
│   │   ├── __init__.py
│   │   ├── supervisor.py        # Supervisor agent (LangGraph)
│   │   ├── finance_agent.py     # Finance domain specialist
│   │   ├── hotel_agent.py       # Hotel domain specialist
│   │   ├── cross_domain_agent.py # Cross-domain analyst
│   │   ├── analyst_agent.py     # Deep analysis agent
│   │   └── guardrails_agent.py  # Safety & hallucination guard
│   │
│   ├── rag/                     # RAG strategies
│   │   ├── __init__.py
│   │   ├── adaptive_rag.py      # Adaptive strategy selector
│   │   ├── corrective_rag.py    # CRAG — self-correcting retrieval
│   │   ├── self_rag.py          # Self-reflective generation
│   │   └── graph_rag.py         # Graph-enhanced RAG
│   │
│   ├── knowledge_graph/         # Knowledge graph
│   │   ├── __init__.py
│   │   ├── entity_extractor.py  # Named entity extraction
│   │   ├── graph_builder.py     # Build & manage knowledge graph
│   │   └── graph_query.py       # Query the knowledge graph
│   │
│   └── evaluation/              # Evaluation & metrics
│       ├── __init__.py
│       └── evaluator.py         # RAGAS evaluation
│
├── scripts/                     # Utility scripts
│   ├── ingest_data.py           # Run data ingestion
│   ├── build_graph.py           # Build knowledge graph
│   └── evaluate.py              # Run evaluation
│
└── tests/                       # Tests
    └── test_rag.py              # Core RAG tests
```

## Workflow

### Phase 1: Data & Foundation (Steps 1-3)
1. Create project structure & install dependencies
2. Build/collect domain-specific datasets
3. Implement data ingestion pipeline with smart chunking

### Phase 2: Retrieval Layer (Steps 4-6)
4. Set up ChromaDB vector store with embeddings
5. Implement BM25 sparse search
6. Build hybrid retriever with reciprocal rank fusion

### Phase 3: Advanced RAG (Steps 7-9)
7. Implement Corrective RAG (CRAG)
8. Implement Self-RAG with reflection
9. Build Adaptive RAG strategy selector

### Phase 4: Knowledge Graph (Step 10)
10. Build knowledge graph with entity extraction

### Phase 5: Multi-Agent System (Steps 11-13)
11. Create domain-specific agents
12. Build supervisor agent with LangGraph
13. Add guardrails agent

### Phase 6: UI & Polish (Steps 14-15)
14. Build Chainlit UI with domain dashboards
15. Add evaluation dashboard & demo preparation

## Coding Standards
- Type hints on all functions
- Docstrings on all public functions
- Error handling with graceful fallbacks
- Logging with structured output
- Config-driven (no hardcoded values)
- Async where beneficial

## Commands
- `pip install -r requirements.txt` — Install dependencies
- `python scripts/ingest_data.py` — Ingest all documents
- `python scripts/build_graph.py` — Build knowledge graph
- `chainlit run app.py` — Launch the chatbot
- `python scripts/evaluate.py` — Run evaluation

## Current Status
- [x] Phase 1: Data & Foundation — 9 domain-specific documents created
- [x] Phase 2: Retrieval Layer — ChromaDB + BM25 + Hybrid RRF + Reranker
- [x] Phase 3: Advanced RAG — Adaptive, Corrective, Self-RAG, Graph RAG
- [x] Phase 4: Knowledge Graph — Entity extraction + NetworkX graph
- [x] Phase 5: Multi-Agent System — Supervisor + 4 domain agents + Guardrails
- [x] Phase 6: UI & Polish — Chainlit UI with pipeline transparency

## Quick Start
```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Set up Groq API key (FREE at console.groq.com)
# Edit .env file and add your GROQ_API_KEY

# 3. Run the chatbot
chainlit run app.py

# The system auto-ingests data and builds the knowledge graph on first run.
```

## Demo Script (for Hackathon Presentation)
1. Show architecture diagram (CLAUDE.md)
2. Launch: `chainlit run app.py`
3. Finance query: "What is Marriott's RevPAR and how does it compare to Hilton?"
4. Hotel query: "What are the dining options and cancellation policy at Grand Horizon?"
5. Cross-domain query: "How do guest satisfaction scores impact hotel financial performance?"
6. Show pipeline transparency in the response
7. Show quality metrics (faithfulness, relevance scores)
8. Show the guardrails by asking an off-topic query


# 1. Create virtual environment (one-time)
python -m venv venv

# 2. Activate venv (every time you open a new terminal)
.\venv\Scripts\Activate

# 3. Install dependencies (one-time)
pip install -r requirements.txt

# 4. Set up .env file with GROQ_API_KEY (one-time)

# 5. (Optional) Pre-ingest data
python scripts/ingest_data.py
python scripts/build_graph.py

# 6. Run the chatbot
chainlit run app.py

# 7. (Optional) Run evaluation
python scripts/evaluate.py