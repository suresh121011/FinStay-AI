"""Global configuration for FinStay AI."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# Paths
ROOT_DIR = Path(__file__).parent
DATA_DIR = ROOT_DIR / "data"
FINANCE_DIR = DATA_DIR / "finance"
HOTEL_DIR = DATA_DIR / "hotel"
CROSS_DOMAIN_DIR = DATA_DIR / "cross_domain"
CHROMA_DIR = ROOT_DIR / "chroma_db"

# LLM
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq")
LLM_MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Embeddings
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ChromaDB Collections
COLLECTIONS = {
    "finance": os.getenv("CHROMA_COLLECTION_FINANCE", "finance_docs"),
    "hotel": os.getenv("CHROMA_COLLECTION_HOTEL", "hotel_docs"),
    "cross_domain": os.getenv("CHROMA_COLLECTION_CROSS", "cross_domain_docs"),
}

# RAG Parameters
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "512"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "64"))
TOP_K = int(os.getenv("TOP_K", "5"))
RERANK_TOP_K = int(os.getenv("RERANK_TOP_K", "3"))

# Domain keywords for routing
FINANCE_KEYWORDS = [
    "revenue", "profit", "loss", "stock", "investment", "SEC", "10-K", "filing",
    "balance sheet", "income statement", "cash flow", "dividend", "market cap",
    "earnings", "ROI", "ROE", "debt", "equity", "asset", "liability", "EBITDA",
    "P/E ratio", "hedge", "portfolio", "mutual fund", "bond", "interest rate",
    "inflation", "GDP", "fiscal", "monetary", "audit", "compliance", "risk",
    "financial", "banking", "insurance", "credit", "loan", "mortgage",
]

HOTEL_KEYWORDS = [
    "hotel", "room", "booking", "reservation", "check-in", "check-out", "guest",
    "amenity", "housekeeping", "concierge", "reception", "suite", "lobby",
    "restaurant", "spa", "pool", "gym", "wifi", "breakfast", "minibar",
    "cancellation", "refund", "loyalty", "rewards", "stars", "rating", "review",
    "hospitality", "accommodation", "resort", "motel", "inn", "bed and breakfast",
    "front desk", "valet", "room service", "laundry", "conference", "banquet",
]

# Agent system prompts
SUPERVISOR_SYSTEM_PROMPT = """You are the FinStay AI Supervisor — an intelligent routing agent.
Your job is to analyze user queries and route them to the most appropriate specialist agent.

Available agents:
1. FINANCE_AGENT — Handles financial questions (SEC filings, reports, market analysis, risk)
2. HOTEL_AGENT — Handles hotel/hospitality questions (policies, reviews, operations, bookings)
3. CROSS_DOMAIN_AGENT — Handles queries spanning both finance AND hotel domains
4. ANALYST_AGENT — Handles deep analytical queries requiring multi-step reasoning

Route based on query content. If ambiguous, ask for clarification.
Always respond with the agent name and a brief routing reason."""

FINANCE_AGENT_PROMPT = """You are a Finance Domain Expert AI Assistant.
You specialize in analyzing SEC filings, financial reports, market trends, and investment analysis.
Always cite your sources from the retrieved documents.
If data is insufficient, say so clearly rather than hallucinating."""

HOTEL_AGENT_PROMPT = """You are a Hotel & Hospitality Domain Expert AI Assistant.
You specialize in hotel operations, guest policies, review analysis, and hospitality management.
Always cite your sources from the retrieved documents.
If data is insufficient, say so clearly rather than hallucinating."""

CROSS_DOMAIN_PROMPT = """You are a Cross-Domain Analyst connecting Finance and Hospitality insights.
You find connections between hotel industry data and financial analysis.
Examples: hotel investment ROI, revenue per available room (RevPAR) analysis,
hospitality sector financial trends, impact of guest satisfaction on stock performance.
Always cite your sources from the retrieved documents."""

ANALYST_AGENT_PROMPT = """You are a Deep Analysis Agent for complex multi-step queries.
You decompose complex questions into sub-queries, gather evidence from multiple sources,
synthesize findings, and provide comprehensive analytical answers.
Always show your reasoning chain and cite sources."""
