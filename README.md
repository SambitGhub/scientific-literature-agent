# 🔬 Agentic Scientific Literature Intelligence System

> An evidence-grounded research assistant that can **search, retrieve, understand, compare, and synthesize scientific papers with citations** — powered by Hybrid Dense/BM25 Retrieval, Cross-Encoder Reranking, Transformer Embeddings, and a **LangGraph Agentic Workflow**.

## 🎯 What This Is (and What It Is NOT)

**This is NOT** a "Chat with PDFs" tutorial clone.

**This IS** a scientifically evaluated agentic retrieval system that:

1. **Searches & Ingests** — Discovers papers via ArXiv API, parses PDFs into structured sections (Abstract, Method, Results, Equations).
2. **Understands & Indexes** — Generates transformer embeddings, builds hybrid dense + sparse (BM25) indices with cross-encoder reranking.
3. **Reasons & Routes** — A LangGraph agent classifies queries, orchestrates retrieval, grades relevance, rewrites failed queries, and detects hallucinations.
4. **Synthesizes & Cites** — Generates grounded answers with inline citations, multi-paper comparison tables, and mathematical equation explanations.
5. **Evaluates Rigorously** — Measures Recall@K, MRR, Faithfulness, Citation Correctness, and Hallucination Rate on a benchmark dataset.

## 🏗️ Architecture

```
                      USER QUERY
                          │
                          ▼
                   ┌──────────────┐
                   │ Query Router │  (LangGraph Node)
                   └──────┬───────┘
                          │  factual / comparison / synthesis / math
                          ▼
                   ┌──────────────┐
                   │   Hybrid     │  Dense (ChromaDB) + BM25
                   │  Retrieval   │  → Reciprocal Rank Fusion
                   └──────┬───────┘
                          │  Top 20 candidates
                          ▼
                   ┌──────────────┐
                   │  Cross-Enc.  │  Rerank (query, chunk) pairs
                   │  Reranker    │
                   └──────┬───────┘
                          │  Top 5 evidence chunks
                          ▼
                   ┌──────────────┐
                   │  Relevance   │  LLM grades each chunk
                   │   Grader     │
                   └──────┬───────┘
                          │
                  Enough? ├────────── No ──→ Query Rewriter ──→ ↻ Re-retrieve
                          │ Yes
                          ▼
                   ┌──────────────┐
                   │  Grounded    │  LLM generates answer
                   │  Generator   │  with inline citations
                   └──────┬───────┘
                          │
                          ▼
                   ┌──────────────┐
                   │ Hallucination│  Verify claims match evidence
                   │   Grader     │
                   └──────┬───────┘
                          │
                 Grounded?├────────── No ──→ Regenerate (max 2 retries)
                          │ Yes
                          ▼
                   ┌──────────────┐
                   │ CITED ANSWER │
                   └──────────────┘
```

## 📊 Key Technical Highlights

| Component | Implementation |
|:---|:---|
| **Agent Orchestration** | LangGraph StateGraph with conditional edges and self-correction loops |
| **Dense Retrieval** | ChromaDB + sentence-transformers embeddings |
| **Sparse Retrieval** | BM25 via rank_bm25 |
| **Hybrid Fusion** | Reciprocal Rank Fusion: RRF(d) = Σ 1/(k + rank(d)) |
| **Reranking** | Cross-Encoder (ms-marco-MiniLM-L-6-v2) |
| **LLM Backend** | Ollama (free, local) / Google Gemini (free tier) |
| **Evaluation** | Recall@K, Precision@K, MRR, NDCG, Faithfulness, Citation Correctness |
| **API** | FastAPI with Pydantic validation |
| **Deployment** | Docker + docker-compose |

## 📁 Project Structure

```
scientific-literature-agent/
├── README.md
├── requirements.txt
├── .env.example
├── Dockerfile
├── docker-compose.yml
├── run_pipeline.py               # End-to-end demo pipeline
├── config/
│   └── settings.py               # Central configuration
├── data/
│   ├── papers/                   # Raw PDF files
│   ├── processed/                # Parsed JSON chunks
│   └── chroma_db/                # Persistent vector store
├── src/
│   ├── ingestion/
│   │   ├── arxiv_fetcher.py      # ArXiv paper discovery & download
│   │   ├── pdf_parser.py         # PDF → structured sections
│   │   └── chunker.py            # Section-aware smart chunking
│   ├── retrieval/
│   │   ├── embeddings.py         # Transformer embedding engine
│   │   ├── vector_store.py       # ChromaDB indexing & querying
│   │   ├── bm25_retriever.py     # BM25 sparse retrieval
│   │   ├── hybrid_retriever.py   # Dense + BM25 fusion (RRF)
│   │   └── reranker.py           # Cross-encoder reranking
│   ├── generation/
│   │   ├── llm_client.py         # Ollama / Gemini unified LLM
│   │   ├── prompts.py            # All prompt templates
│   │   └── synthesizer.py        # Grounded generation + citations
│   ├── agents/
│   │   ├── state.py              # LangGraph state schema
│   │   ├── graph.py              # LangGraph workflow definition
│   │   ├── nodes.py              # Agent node functions
│   │   └── tools.py              # LangChain-compatible tools
│   ├── evaluation/
│   │   ├── benchmark.py          # Benchmark dataset loader
│   │   ├── retrieval_metrics.py  # IR metrics (Recall, MRR, NDCG)
│   │   ├── generation_metrics.py # Faithfulness, citations, hallucinations
│   │   └── run_eval.py           # End-to-end evaluation runner
│   └── api/
│       └── app.py                # FastAPI endpoints
├── benchmarks/
│   └── questions.json            # 100+ research questions with ground truth
└── tests/
    ├── test_parser.py
    ├── test_retrieval.py
    └── test_generation.py
```

## 🚀 Quick Start

### Prerequisites

1. **Python 3.11+**
2. **Ollama** (for free local LLM inference):
   ```bash
   # Install Ollama: https://ollama.com
   ollama pull llama3.1:8b
   ```

### Installation

```bash
# Clone the repository
git clone https://github.com/your-username/scientific-literature-agent.git
cd scientific-literature-agent

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Linux/Mac
# or: venv\Scripts\activate  # Windows

# Install dependencies
pip install -r requirements.txt

# Copy environment template
cp .env.example .env
```

### Run the Pipeline

```bash
# 1. Ingest papers (downloads from ArXiv)
python run_pipeline.py --stage ingest --query "variational autoencoder tabular data"

# 2. Run a research query
python run_pipeline.py --stage query --question "How do VAEs compare to GANs for tabular data generation?"

# 3. Run evaluation benchmark
python run_pipeline.py --stage evaluate

# 4. Start the API server
python -m src.api.app
```

## 🧮 Mathematical Foundations

### Reciprocal Rank Fusion (RRF)
$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}$$
where $r$ is a ranker (Dense or BM25), $\text{rank}_r(d)$ is the rank of document $d$ in ranker $r$, and $k=60$ is a smoothing constant.

### Cosine Similarity (Dense Retrieval)
$$\text{sim}(\mathbf{q}, \mathbf{d}) = \frac{\mathbf{q} \cdot \mathbf{d}}{\|\mathbf{q}\| \cdot \|\mathbf{d}\|}$$

### BM25 Score (Sparse Retrieval)
$$\text{BM25}(q, d) = \sum_{t \in q} \text{IDF}(t) \cdot \frac{f(t, d) \cdot (k_1 + 1)}{f(t, d) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$

### Mean Reciprocal Rank (MRR)
$$\text{MRR} = \frac{1}{|Q|} \sum_{i=1}^{|Q|} \frac{1}{\text{rank}_i}$$

## 📈 Evaluation Metrics

| Category | Metric | Description |
|:---|:---|:---|
| **Retrieval** | Recall@K | Fraction of relevant docs in top-K |
| **Retrieval** | Precision@K | Fraction of top-K that are relevant |
| **Retrieval** | MRR | Mean Reciprocal Rank |
| **Retrieval** | NDCG@K | Normalized Discounted Cumulative Gain |
| **Generation** | Faithfulness | Are generated claims supported by evidence? |
| **Generation** | Citation Correctness | Does each citation support its claim? |
| **Generation** | Answer Relevance | Does the answer address the question? |
| **Generation** | Hallucination Rate | Frequency of unsupported claims |

## 🛠️ Tech Stack

- **Agent Framework**: LangGraph + LangChain
- **Vector DB**: ChromaDB (persistent)
- **Embeddings**: sentence-transformers (all-MiniLM-L6-v2)
- **Reranking**: Cross-Encoder (ms-marco-MiniLM-L-6-v2)
- **Sparse Retrieval**: BM25 (rank_bm25)
- **LLM**: Ollama (llama3.1:8b) / Google Gemini (free tier)
- **PDF Parsing**: PyMuPDF
- **Paper Discovery**: ArXiv API
- **API**: FastAPI + Pydantic
- **Deployment**: Docker
- **Evaluation**: Custom Ragas-style metrics framework

## 📄 License

MIT License
