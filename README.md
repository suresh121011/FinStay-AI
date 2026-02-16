# FinStay AI — Intelligent Agentic RAG for Finance & Hospitality

> A domain-specific, multi-agent Retrieval-Augmented Generation (RAG) system that delivers accurate, verifiable, and secure AI-powered answers for the **Finance** and **Hotel/Hospitality** industries — built entirely on open-source technologies.

---

## Table of Contents

- [Problem Statement](#problem-statement)
- [Solution Overview](#solution-overview)
- [System Architecture](#system-architecture)
- [How It Works — Step-by-Step Pipeline](#how-it-works--step-by-step-pipeline)
- [Technologies Used](#technologies-used)
- [Data Source](#data-source)
- [Privacy & Security Design](#privacy--security-design)
- [Key Features](#key-features)
- [Use Cases](#use-cases)
- [Getting Started](#getting-started)
- [Project Structure](#project-structure)
- [Future Improvements](#future-improvements)

---

## Problem Statement

Enterprises in the **finance and hospitality** sectors work with large volumes of private, sensitive documents — SEC 10-K filings, internal financial reports, hotel operating procedures, guest review data, and investment analyses. Existing AI chatbots either:

1. **Lack domain expertise** — general-purpose LLMs hallucinate financial figures and misinterpret hospitality policies.
2. **Rely on internet search** — exposing confidential enterprise data to external APIs and third-party services.
3. **Provide unverifiable answers** — no source transparency, no quality scoring, no self-correction mechanism.
4. **Cannot cross-reference domains** — no ability to analyze how guest satisfaction impacts hotel stock performance or how investment strategies affect hospitality operations.

Organizations need an AI system that is **accurate, auditable, private, and intelligent enough to reason across multiple business domains**.

---

## Solution Overview

**FinStay AI** is an **Agentic RAG (Retrieval-Augmented Generation)** chatbot that solves these problems through a multi-layered intelligent pipeline:

- **Adaptive Strategy Selection** — Automatically determines the best retrieval and reasoning approach based on query complexity (simple lookup → multi-step decomposition → self-correcting retrieval).
- **Hybrid Search** — Combines semantic (dense vector) and keyword (sparse BM25) search with Reciprocal Rank Fusion (RRF) for comprehensive document retrieval.
- **Multi-Agent Architecture** — Specialized AI agents for Finance, Hotel, Cross-Domain Analysis, and Deep Analytical reasoning, orchestrated by a Supervisor Agent.
- **Self-Correcting Pipeline** — Built-in answer grounding verification and automatic regeneration when quality is insufficient.
- **Full Source Transparency** — Every answer explicitly cites the internal documents it was generated from, with visible quality scores.
- **Enterprise-Grade Privacy** — All processing happens on internal/private documents with zero internet dependency.

---

## System Architecture

```
┌──────────────────────────────────────────────────────────────────────┐
│                      FINSTAY AI — AGENTIC RAG                        │
├──────────────────────────────────────────────────────────────────────┤
│                                                                      │
│   ┌──────────────┐                                                   │
│   │  Chainlit     │  Interactive Chat UI (localhost:8000)             │
│   │  Web Interface│  with Pipeline Transparency & Quality Scores     │
│   └──────┬───────┘                                                   │
│          │                                                           │
│   ┌──────▼──────────────────────────────────────────────────────┐    │
│   │           SUPERVISOR AGENT (LangGraph Orchestrator)          │    │
│   │   Routes queries → Selects strategy → Orchestrates agents    │    │
│   └──┬──────────┬──────────┬──────────┬──────────┬─────────────┘    │
│      │          │          │          │          │                    │
│   ┌──▼───┐  ┌──▼───┐  ┌──▼─────┐ ┌──▼─────┐ ┌──▼────────────┐     │
│   │Finance│  │Hotel │  │ Cross  │ │Analyst │ │  Guardrails   │     │
│   │Agent  │  │Agent │  │ Domain │ │ Agent  │ │  Agent        │     │
│   └──┬────┘  └──┬───┘  └──┬────┘ └──┬────┘ │(Safety + PII) │     │
│      │          │          │         │       └───────────────┘     │
│   ┌──▼──────────▼──────────▼─────────▼─────────────────────────┐    │
│   │            ADAPTIVE RAG ENGINE                               │    │
│   │  ┌──────────┐ ┌─────────┐ ┌─────────┐ ┌───────────────┐    │    │
│   │  │Corrective│ │Self-RAG │ │Graph    │ │Hybrid Search  │    │    │
│   │  │RAG (CRAG)│ │Reflect  │ │RAG      │ │(Dense+Sparse) │    │    │
│   │  └──────────┘ └─────────┘ └─────────┘ └───────────────┘    │    │
│   └────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│   ┌──────────────────────────▼──────────────────────────────────┐    │
│   │            RETRIEVAL LAYER                                   │    │
│   │  ChromaDB (dense vectors) + BM25 (sparse) + NetworkX (KG)   │    │
│   │  Embeddings: all-MiniLM-L6-v2 (22M params, local)           │    │
│   │  Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2             │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                              │                                       │
│   ┌──────────────────────────▼──────────────────────────────────┐    │
│   │            INTERNAL KNOWLEDGE BASE (Private Documents)       │    │
│   │  Finance: SEC 10-K filings, financial reports, market FAQs   │    │
│   │  Hotel: policies, reviews, operations guides                 │    │
│   │  Cross-Domain: hotel investment & financial analysis         │    │
│   └──────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────────────────────────────────────────┘
```

---

## How It Works — Step-by-Step Pipeline

Every user query flows through a **9-step intelligent pipeline**:

### Step 1 · Query Classification
The **Adaptive RAG Engine** analyzes the incoming query to determine:
- **Domain**: Finance, Hotel, Cross-Domain, or General
- **Complexity**: Simple, Moderate, or Complex
- **Strategy**: Direct retrieval, Corrective RAG, Self-RAG, Decomposed, Graph-Enhanced, or Full Pipeline

### Step 2 · Guardrails Pre-Check
The **Guardrails Agent** performs safety screening:
- Domain boundary enforcement (blocks medical, legal, political queries)
- Toxicity detection
- PII leak prevention (SSN, credit card, email, phone redaction)

### Step 3 · Hybrid Document Retrieval
The **Hybrid Retriever** searches the internal knowledge base using two methods simultaneously:
- **Dense Search** (ChromaDB): Semantic similarity using `all-MiniLM-L6-v2` embeddings
- **Sparse Search** (BM25): Keyword matching for precise term lookups
- Results are fused using **Reciprocal Rank Fusion (RRF)** with configurable weights (60% dense / 40% sparse)

### Step 4 · Strategy-Specific Processing
Depending on the classified strategy:
- **Corrective RAG (CRAG)**: Grades each document for relevance (Relevant / Ambiguous / Irrelevant), rewrites low-quality queries, retries retrieval
- **Graph-Enhanced RAG**: Enriches results with entity relationships from the Knowledge Graph (64 nodes, 397 edges)

### Step 5 · Cross-Encoder Reranking
Retrieved documents are reranked using a **cross-encoder model** (`ms-marco-MiniLM-L-6-v2`) that considers query-document pairs jointly for more accurate relevance scoring.

### Step 6 · Answer Generation
The **domain-specific agent** (Finance / Hotel / Cross-Domain / Analyst) constructs a specialized prompt with the retrieved context and sends it to the LLM:
- **Primary**: Groq API (free tier) running `llama-3.3-70b-versatile`
- **Alternative**: Local Ollama with Mistral 7B
- **Fallback**: Context-only mode (no LLM, returns raw document excerpts)

### Step 7 · Self-RAG Reflection
For moderate and complex queries, the **Self-RAG module** checks answer grounding:
- Computes a grounding score (% of answer claims supported by source documents)
- If grounding is insufficient, automatically regenerates with an improved prompt

### Step 8 · Guardrails Post-Check
Final safety screening on the generated answer:
- PII redaction in the response
- Quality validation (length, uncertainty detection)
- Toxicity filtering

### Step 9 · Evaluation Scoring
Every response is scored on four RAGAS-inspired metrics:

| Metric | Weight | What It Measures |
|---|---|---|
| **Context Relevance** | 20% | Are the retrieved documents relevant to the query? |
| **Answer Relevance** | 30% | Does the answer address the user's question? |
| **Faithfulness** | 30% | Is the answer grounded in source documents? |
| **Completeness** | 20% | Does the answer fully address all parts of the query? |

The **Overall Score** is a weighted average of all four metrics, displayed alongside every response.

---

## Technologies Used

| Component | Technology | Role |
|---|---|---|
| **LLM (Cloud)** | Groq API + LLaMA 3.3 70B | Fast, free-tier inference for answer generation |
| **LLM (Local)** | Ollama + Mistral 7B | Offline alternative for local inference |
| **Embeddings** | `all-MiniLM-L6-v2` (Sentence Transformers) | 22M parameter model for semantic search |
| **Vector Database** | ChromaDB | Persistent, embedded vector store — zero cloud dependency |
| **Sparse Search** | `rank-bm25` | BM25 keyword matching for term-level precision |
| **Knowledge Graph** | NetworkX | Entity extraction and relationship mapping across documents |
| **Reranker** | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Cross-encoder reranking for relevance refinement |
| **Agent Framework** | LangGraph + LangChain | Multi-agent orchestration and RAG pipelines |
| **UI** | Chainlit | Interactive chat interface with message streaming |
| **Evaluation** | Custom RAGAS-inspired metrics | Faithfulness, relevance, completeness scoring |
| **Language** | Python 3.10+ | Core runtime |

---

## Data Source

> **FinStay AI operates exclusively on an internal, private knowledge base. It does NOT access the internet for answering queries.**

### Internal Document Corpus

| Domain | Documents | Contents |
|---|---|---|
| **Finance** | `marriott_10k_excerpt.txt`, `hilton_10k_excerpt.txt` | SEC 10-K annual filings |
| **Finance** | `hospitality_sector_analysis.txt`, `hotel_reit_analysis.txt` | Financial reports and REIT analysis |
| **Finance** | `financial_terms_faq.txt` | Market terminology and Q&A |
| **Hotel** | `grand_horizon_hotel_policies.txt`, `coastal_breeze_resort_policies.txt` | Hotel policies and procedures |
| **Hotel** | `hotel_operations_guide.txt` | Operational procedures and standards |
| **Hotel** | `hotel_reviews_dataset.txt` | Guest review analysis data |
| **Cross-Domain** | `hotel_investment_analysis.txt` | Hospitality investment and financial analysis |

Every response begins with a **📚 Data Source** attribution header listing the exact documents retrieved.

---

## Privacy & Security Design

FinStay AI is designed for **enterprise deployment** with a privacy-first architecture:

| Security Feature | Implementation |
|---|---|
| **No Internet Access** | All retrieval happens from the internal ChromaDB vector store and local BM25 index. No web search is performed. |
| **Local Embeddings** | The `all-MiniLM-L6-v2` model runs locally — document contents are never sent to external embedding APIs. |
| **PII Protection** | Automatic detection and redaction of SSNs, credit card numbers, emails, and phone numbers in both queries and responses. |
| **Domain Boundaries** | Queries outside Finance and Hospitality are blocked to prevent misuse (medical, legal, political, harmful content). |
| **Toxicity Filtering** | Harmful input/output patterns are detected and blocked. |
| **Source Attribution** | Every answer cites exactly which internal documents were used, enabling full auditability. |
| **Local LLM Option** | Ollama support allows 100% on-premise deployment with no data leaving the network. |

> **Why this matters**: Financial filings and hotel operational data are sensitive. FinStay AI ensures that no document content flows to external servers, no query history is logged externally, and every answer can be traced back to specific source documents.

---

## Key Features

- **🔍 Hybrid Retrieval** — Dense (semantic) + Sparse (BM25) search with Reciprocal Rank Fusion for comprehensive document matching
- **🔄 Self-Correcting Pipeline** — Corrective RAG grades documents, rewrites poor queries; Self-RAG checks answer grounding and regenerates
- **📊 Real-Time Evaluation Scoring** — Every response is scored on faithfulness, relevance, and completeness (RAGAS-inspired)
- **📚 Source Transparency** — Every answer shows the exact documents retrieved, retrieval method, and domain classification
- **🔒 Secure Internal Knowledge Base** — Zero internet dependency, local embeddings, PII redaction, domain boundary enforcement
- **🤖 Multi-Agent Architecture** — Specialized Finance, Hotel, Cross-Domain, and Analyst agents with intelligent routing
- **🕸️ Knowledge Graph** — Entity extraction and relationship mapping across 64 nodes and 397 edges for contextual enrichment
- **⚡ Adaptive Strategy Selection** — Automatically picks the optimal RAG strategy based on query complexity and domain

---

## Use Cases

| Use Case | Example Query |
|---|---|
| **Financial Risk Analysis** | *"What are Marriott's key risk factors from their SEC 10-K filing?"* |
| **Investment Due Diligence** | *"Compare Hilton and Marriott RevPAR performance"* |
| **Compliance & Policy QA** | *"What is the cancellation and refund policy at Grand Horizon Hotel?"* |
| **Operational Intelligence** | *"What are the housekeeping standards for premium suites?"* |
| **Guest Sentiment Analysis** | *"What do guest reviews say about dining options?"* |
| **Cross-Domain Analysis** | *"How do guest satisfaction scores impact hotel financial performance?"* |
| **REIT Investment Research** | *"What is the ROI outlook for hotel REIT investments?"* |
| **Hospitality Sector Trends** | *"What are the key financial trends in the hospitality sector?"* |

---

## Getting Started

### Prerequisites

- Python 3.10+
- A [Groq API key](https://console.groq.com) (free tier) **or** [Ollama](https://ollama.com) for local LLM

### Installation

```bash
# 1. Clone the repository
git clone <repo-url>
cd srs_rag

# 2. Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate        # Windows
# source venv/bin/activate     # macOS/Linux

# 3. Install all dependencies
pip install -r requirements.txt

# 4. Configure environment variables
cp .env.example .env
# Edit .env and add your GROQ_API_KEY
```

### Running the Application

```bash
# Launch the chatbot (auto-ingests data on first run)
chainlit run app.py

# Open in browser → http://localhost:8000
```

### Optional Commands

```bash
# Pre-ingest documents manually
python scripts/ingest_data.py

# Build the knowledge graph
python scripts/build_graph.py

# Run evaluation on sample queries
python scripts/evaluate.py
```

---

## Project Structure

```
srs_rag/
├── app.py                       # Chainlit app — main entry point
├── config.py                    # Global configuration & domain keywords
├── requirements.txt             # Python dependencies
├── .env.example                 # Environment variable template
│
├── data/                        # Internal Knowledge Base
│   ├── finance/
│   │   ├── sec_filings/         # Marriott & Hilton 10-K excerpts
│   │   ├── financial_reports/   # Hospitality sector & REIT analysis
│   │   └── market_faqs/         # Financial terminology Q&A
│   ├── hotel/
│   │   ├── policies/            # Grand Horizon & Coastal Breeze policies
│   │   ├── operations/          # Hotel operations guide
│   │   └── reviews/             # Guest review dataset
│   └── cross_domain/
│       └── hotel_finance/       # Hotel investment analysis
│
├── src/
│   ├── ingestion/               # Document loading, chunking, preprocessing
│   ├── retrieval/               # ChromaDB, BM25, Hybrid RRF, Reranker, Graph
│   ├── rag/                     # Adaptive, Corrective, Self-RAG, Graph RAG
│   ├── agents/                  # Supervisor, Finance, Hotel, Cross-Domain, Guardrails
│   ├── knowledge_graph/         # Entity extraction, graph builder, graph queries
│   └── evaluation/              # RAGAS-inspired evaluation metrics
│
├── scripts/                     # Utility scripts (ingest, build graph, evaluate)
└── tests/                       # Unit tests
```

---

## Future Improvements

| Enhancement | Description |
|---|---|
| **LLM-Powered Grading** | Replace heuristic document grading with LLM-based relevance assessment for CRAG |
| **Streaming Responses** | Stream LLM tokens to the UI for real-time answer generation |
| **Document Upload** | Allow users to upload new documents through the chat interface |
| **Multi-Modal Support** | Process PDFs with tables, charts, and images using vision models |
| **Advanced Knowledge Graph** | LLM-based entity and relationship extraction (instead of heuristic NER) |
| **User Authentication** | Role-based access control for different document sensitivity levels |
| **Conversation Memory** | Multi-turn context tracking for follow-up questions |
| **Deployment** | Docker containerization and cloud deployment (AWS/GCP/Azure) |
| **Fine-Tuned Embeddings** | Domain-specific embedding models for improved retrieval accuracy |
| **A/B Testing** | Compare RAG strategies and LLM providers with automated benchmarking |

---

## License

This project is open-source and built entirely with free, open-source technologies.

---

<p align="center">
  <b>Built with ❤️ for the AI Modules & Intelligent Systems Hackathon</b><br>
  <i>FinStay AI — Where Finance Meets Hospitality Intelligence</i>
</p>
