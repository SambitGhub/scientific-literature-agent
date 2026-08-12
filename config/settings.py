# ─────────────────────────────────────────────────────────────────────
# settings.py — Central Configuration for Scientific Literature Agent
# ─────────────────────────────────────────────────────────────────────
#
# All paths, model names, retrieval parameters, chunking settings,
# and prompt configuration are defined here. Every module imports
# from this file to ensure consistency.
# ─────────────────────────────────────────────────────────────────────

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ──────────────────────────────────────────────
# 1. DIRECTORY PATHS
# ──────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
PAPERS_DIR = DATA_DIR / "papers"
PROCESSED_DIR = DATA_DIR / "processed"
CHROMA_DIR = DATA_DIR / "chroma_db"
BENCHMARKS_DIR = PROJECT_ROOT / "benchmarks"
OUTPUT_DIR = PROJECT_ROOT / "outputs"
FIGURES_DIR = OUTPUT_DIR / "figures"
LOGS_DIR = OUTPUT_DIR / "logs"

# Create directories if they don't exist
for d in [PAPERS_DIR, PROCESSED_DIR, CHROMA_DIR, BENCHMARKS_DIR, FIGURES_DIR, LOGS_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# ──────────────────────────────────────────────
# 2. LLM CONFIGURATION
# ──────────────────────────────────────────────
# Primary: Ollama (free, local)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1:8b")

# Fallback: Google Gemini (free tier)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# Which backend to use: "ollama" or "gemini"
LLM_BACKEND = os.getenv("LLM_BACKEND", "ollama")

# LLM generation parameters
LLM_TEMPERATURE = 0.1          # Low temperature for factual responses
LLM_MAX_TOKENS = 2048
LLM_TOP_P = 0.9

# ──────────────────────────────────────────────
# 3. EMBEDDING CONFIGURATION
# ──────────────────────────────────────────────
# Models to compare in the embedding experiment
EMBEDDING_MODELS = {
    "minilm": "all-MiniLM-L6-v2",
    "mpnet": "all-mpnet-base-v2",
    "bge-small": "BAAI/bge-small-en-v1.5",
}

# Default embedding model for production
DEFAULT_EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "all-MiniLM-L6-v2"
)
EMBEDDING_DIMENSION = 384  # Dimension for all-MiniLM-L6-v2

# ──────────────────────────────────────────────
# 4. RERANKER CONFIGURATION
# ──────────────────────────────────────────────
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
RERANKER_TOP_K = 5             # Final top-k after reranking

# ──────────────────────────────────────────────
# 5. CHUNKING CONFIGURATION
# ──────────────────────────────────────────────
CHUNK_SIZE = 512               # Max tokens per chunk
CHUNK_OVERLAP = 64             # Overlap between consecutive chunks
MIN_CHUNK_SIZE = 50            # Discard chunks shorter than this

# ──────────────────────────────────────────────
# 6. RETRIEVAL CONFIGURATION
# ──────────────────────────────────────────────
# Dense retrieval
DENSE_TOP_K = 20               # Top-k from dense vector search

# BM25 sparse retrieval
BM25_TOP_K = 20                # Top-k from BM25

# Hybrid fusion
HYBRID_ALPHA = 0.6             # Weight for dense scores (1-alpha for BM25)
HYBRID_TOP_K = 20              # Top-k after fusion before reranking

# Reciprocal Rank Fusion
RRF_K = 60                     # Constant k in RRF formula: 1/(k + rank)

# Relevance grading threshold
RELEVANCE_THRESHOLD = 0.5      # Minimum relevance score to keep a chunk

# ──────────────────────────────────────────────
# 7. AGENT CONFIGURATION
# ──────────────────────────────────────────────
MAX_RETRIEVAL_ITERATIONS = 3   # Max query rewrite loops
MAX_GENERATION_RETRIES = 2     # Max regeneration on hallucination
MIN_RELEVANT_CHUNKS = 2        # Minimum relevant chunks before generating

# Query types the router can classify
QUERY_TYPES = [
    "factual",      # Single-answer factual question
    "comparison",   # Compare methods/models/approaches
    "synthesis",    # Synthesize findings across papers
    "math",         # Mathematical equation explanation
    "summary",      # Summarize a specific paper
]

# ──────────────────────────────────────────────
# 8. ARXIV CONFIGURATION
# ──────────────────────────────────────────────
ARXIV_MAX_RESULTS = 30         # Max papers per search query
ARXIV_SORT_BY = "relevance"    # "relevance" or "submittedDate"
ARXIV_CATEGORIES = [
    "cs.LG",    # Machine Learning
    "cs.AI",    # Artificial Intelligence
    "cs.CV",    # Computer Vision
    "cs.CL",    # Computation and Language (NLP)
    "stat.ML",  # Statistics - Machine Learning
    "cs.IR",    # Information Retrieval
    "math.OC",  # Optimization and Control
]

# ──────────────────────────────────────────────
# 9. SECTION DETECTION PATTERNS
# ──────────────────────────────────────────────
# Regex patterns for detecting paper sections
SECTION_PATTERNS = {
    "abstract": r"(?i)^(?:\d+\.?\s*)?abstract\s*$",
    "introduction": r"(?i)^(?:\d+\.?\s*)?introduction\s*$",
    "related_work": r"(?i)^(?:\d+\.?\s*)?(?:related\s+work|background|literature\s+review|prior\s+work)\s*$",
    "methodology": r"(?i)^(?:\d+\.?\s*)?(?:method(?:ology|s)?|approach|model|framework|proposed\s+(?:method|approach|model))\s*$",
    "experiments": r"(?i)^(?:\d+\.?\s*)?(?:experiment(?:s|al)?(?:\s+(?:setup|results))?|evaluation|results(?:\s+and\s+(?:discussion|analysis))?)\s*$",
    "discussion": r"(?i)^(?:\d+\.?\s*)?(?:discussion|analysis)\s*$",
    "conclusion": r"(?i)^(?:\d+\.?\s*)?(?:conclusion(?:s)?(?:\s+and\s+future\s+work)?|summary|final\s+remarks)\s*$",
    "references": r"(?i)^(?:\d+\.?\s*)?(?:references|bibliography)\s*$",
}

# ──────────────────────────────────────────────
# 10. CHROMADB CONFIGURATION
# ──────────────────────────────────────────────
CHROMA_COLLECTION_NAME = "scientific_papers"
CHROMA_DISTANCE_METRIC = "cosine"  # "cosine", "l2", or "ip"

# ──────────────────────────────────────────────
# 11. EVALUATION CONFIGURATION
# ──────────────────────────────────────────────
EVAL_K_VALUES = [1, 3, 5, 10]  # K values for Recall@K, Precision@K
EVAL_BATCH_SIZE = 10           # Process evaluation questions in batches

# ──────────────────────────────────────────────
# 12. API CONFIGURATION
# ──────────────────────────────────────────────
API_HOST = "0.0.0.0"
API_PORT = 8000
API_TITLE = "Scientific Literature Intelligence API"
API_VERSION = "1.0.0"

# ──────────────────────────────────────────────
# 13. LOGGING & DISPLAY
# ──────────────────────────────────────────────
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
RICH_CONSOLE_WIDTH = 100
