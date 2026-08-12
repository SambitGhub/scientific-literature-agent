"""
run_pipeline.py — End-to-End Scientific Literature Agent Pipeline
=================================================================

Orchestrates the full pipeline:
  Stage 1: Paper ingestion (ArXiv search, download, parse, chunk, index)
  Stage 2: Research query (run through LangGraph agent)
  Stage 3: Evaluation (benchmark retrieval & generation metrics)
  Stage 4: API server (start FastAPI)

Usage:
    python run_pipeline.py --stage ingest --query "variational autoencoder tabular data"
    python run_pipeline.py --stage query --question "How do VAEs compare to GANs?"
    python run_pipeline.py --stage evaluate
    python run_pipeline.py --stage api
    python run_pipeline.py --stage demo  (runs ingestion + sample queries)
"""

import argparse
import json
import sys

# Fix Windows console encoding for Unicode output
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import time
import logging
from pathlib import Path
from typing import Optional

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent))

from config.settings import (
    PAPERS_DIR,
    PROCESSED_DIR,
    CHROMA_DIR,
    BENCHMARKS_DIR,
    OUTPUT_DIR,
    FIGURES_DIR,
    LLM_BACKEND,
    OLLAMA_MODEL,
    GEMINI_MODEL,
    DEFAULT_EMBEDDING_MODEL,
    RERANKER_MODEL,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("pipeline")


def print_banner():
    """Print the pipeline banner."""
    print()
    print("╔══════════════════════════════════════════════════════════════════╗")
    print("║  🔬 AGENTIC SCIENTIFIC LITERATURE INTELLIGENCE SYSTEM          ║")
    print("║  Hybrid RAG · LangGraph Agents · Evidence-Grounded Synthesis   ║")
    print("╚══════════════════════════════════════════════════════════════════╝")
    print()
    print(f"  LLM Backend     : {LLM_BACKEND} ({OLLAMA_MODEL if LLM_BACKEND == 'ollama' else GEMINI_MODEL})")
    print(f"  Embedding Model : {DEFAULT_EMBEDDING_MODEL}")
    print(f"  Reranker Model  : {RERANKER_MODEL}")
    print(f"  Papers Dir      : {PAPERS_DIR}")
    print(f"  Vector DB       : {CHROMA_DIR}")
    print()


def stage_ingest(query: str, max_results: int = 30):
    """
    Stage 1: Ingest papers from ArXiv.
    
    Search → Download PDFs → Parse into sections → Chunk → Embed → Index in ChromaDB.
    """
    from src.ingestion.arxiv_fetcher import search_papers, bulk_download
    from src.ingestion.pdf_parser import parse_paper
    from src.ingestion.chunker import chunk_paper, chunk_all_papers
    from src.retrieval.embeddings import EmbeddingEngine
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever

    print("=" * 66)
    print("  STAGE 1: PAPER INGESTION")
    print("=" * 66)
    start = time.time()

    # Step 1: Search and download papers
    print("\n📡 Step 1/4: Searching ArXiv and downloading papers...")
    papers_metadata = bulk_download(query, max_results=max_results)
    print(f"  ✅ Downloaded {len(papers_metadata)} papers to {PAPERS_DIR}")

    # Step 2: Parse PDFs into structured sections
    print("\n📄 Step 2/4: Parsing PDFs into structured sections...")
    parsed_papers = []
    for meta in papers_metadata:
        pdf_path = Path(meta.get("local_path", ""))
        if pdf_path.exists():
            try:
                parsed = parse_paper(pdf_path, arxiv_metadata=meta)
                parsed_papers.append(parsed)
                print(f"  ✓ Parsed: {parsed.get('title', 'Unknown')[:60]}...")
            except Exception as e:
                print(f"  ✗ Failed to parse {pdf_path.name}: {e}")
    print(f"  ✅ Successfully parsed {len(parsed_papers)}/{len(papers_metadata)} papers")

    # Save parsed papers as JSON
    processed_file = PROCESSED_DIR / "parsed_papers.json"
    with open(processed_file, "w", encoding="utf-8") as f:
        json.dump(parsed_papers, f, indent=2, default=str)
    print(f"  💾 Saved parsed papers to {processed_file}")

    # Step 3: Chunk papers
    print("\n✂️  Step 3/4: Chunking papers (section-aware, LaTeX-preserving)...")
    all_chunks = chunk_all_papers(parsed_papers)
    print(f"  ✅ Created {len(all_chunks)} chunks from {len(parsed_papers)} papers")

    # Save chunks
    chunks_file = PROCESSED_DIR / "chunks.json"
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, default=str)

    # Step 4: Embed and index
    print("\n🧠 Step 4/4: Embedding chunks and indexing in ChromaDB + BM25...")
    embedding_engine = EmbeddingEngine()
    vector_store = VectorStore(embedding_engine=embedding_engine)
    vector_store.index_chunks(all_chunks)

    bm25 = BM25Retriever()
    bm25.fit(all_chunks)
    bm25.save(PROCESSED_DIR / "bm25_index.pkl")

    stats = vector_store.get_collection_stats()
    elapsed = time.time() - start
    print(f"\n{'─' * 66}")
    print(f"  📊 Index Stats:")
    print(f"     Total chunks indexed : {stats.get('total_chunks', 0)}")
    print(f"     Unique papers        : {stats.get('unique_papers', 0)}")
    print(f"     Embedding model      : {DEFAULT_EMBEDDING_MODEL}")
    print(f"  ⏱️  Total time: {elapsed:.1f}s")
    print(f"{'─' * 66}")

    return vector_store, bm25


def stage_query(question: str, vector_store=None, bm25=None):
    """
    Stage 2: Run a research query through the LangGraph agent.
    """
    from src.retrieval.embeddings import EmbeddingEngine
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import Reranker
    from src.generation.llm_client import LLMClient
    from src.generation.synthesizer import Synthesizer
    from src.agents.graph import build_research_graph, run_research_query

    print("=" * 66)
    print("  STAGE 2: RESEARCH QUERY")
    print("=" * 66)
    print(f"\n  📝 Query: {question}")
    start = time.time()

    # Initialize components if not provided
    if vector_store is None:
        embedding_engine = EmbeddingEngine()
        vector_store = VectorStore(embedding_engine=embedding_engine)
    if bm25 is None:
        bm25 = BM25Retriever()
        bm25_path = PROCESSED_DIR / "bm25_index.pkl"
        if bm25_path.exists():
            bm25.load(bm25_path)

    # Build pipeline components
    hybrid_retriever = HybridRetriever(vector_store=vector_store, bm25=bm25)
    reranker = Reranker()
    llm_client = LLMClient()
    synthesizer = Synthesizer(llm_client=llm_client)

    # Build and run the agent graph
    print("\n  🤖 Building LangGraph research agent...")
    graph = build_research_graph(
        synthesizer=synthesizer,
        hybrid_retriever=hybrid_retriever,
        reranker=reranker,
    )

    print("  🔍 Executing agentic workflow...\n")
    result = run_research_query(graph, question)

    elapsed = time.time() - start

    # Display results
    print(f"\n{'─' * 66}")
    print(f"  📋 RESULT")
    print(f"{'─' * 66}")
    print(f"\n  Query Type: {result.get('query_type', 'unknown')}")
    print(f"\n  Answer:")
    print(f"  {'─' * 60}")

    answer = result.get("generation", "No answer generated.")
    # Wrap answer text
    for line in answer.split("\n"):
        print(f"  {line}")

    citations = result.get("citations", [])
    if citations:
        print(f"\n  📚 Citations ({len(citations)}):")
        for i, cite in enumerate(citations, 1):
            title = cite.get("title", "Unknown")
            year = cite.get("year", "")
            print(f"     [{i}] {title} ({year})")

    print(f"\n  ⏱️  Processing time: {elapsed:.1f}s")
    print(f"  📊 Chunks retrieved: {len(result.get('graded_chunks', []))}")
    print(f"  ✅ Hallucination check: {'Passed' if result.get('hallucination_check') else 'Warning'}")
    print(f"{'─' * 66}")

    return result


def stage_evaluate():
    """
    Stage 3: Run the evaluation benchmark.
    """
    from src.evaluation.benchmark import BenchmarkDataset, create_sample_benchmark
    from src.evaluation.run_eval import run_full_evaluation, generate_eval_report
    from src.retrieval.embeddings import EmbeddingEngine
    from src.retrieval.vector_store import VectorStore
    from src.retrieval.bm25_retriever import BM25Retriever
    from src.retrieval.hybrid_retriever import HybridRetriever
    from src.retrieval.reranker import Reranker
    from src.generation.llm_client import LLMClient
    from src.generation.synthesizer import Synthesizer
    from src.agents.graph import build_research_graph

    print("=" * 66)
    print("  STAGE 3: EVALUATION BENCHMARK")
    print("=" * 66)
    start = time.time()

    # Load or create benchmark
    benchmark = BenchmarkDataset()
    if not benchmark.load():
        print("\n  ⚠️  No benchmark found. Creating sample benchmark...")
        questions = create_sample_benchmark()
        benchmark.questions = questions
        benchmark.save()

    print(f"\n  📊 Loaded {len(benchmark.questions)} benchmark questions")

    # Initialize components
    embedding_engine = EmbeddingEngine()
    vector_store = VectorStore(embedding_engine=embedding_engine)
    bm25 = BM25Retriever()
    bm25_path = PROCESSED_DIR / "bm25_index.pkl"
    if bm25_path.exists():
        bm25.load(bm25_path)

    hybrid_retriever = HybridRetriever(vector_store=vector_store, bm25=bm25)
    reranker = Reranker()
    llm_client = LLMClient()
    synthesizer = Synthesizer(llm_client=llm_client)
    graph = build_research_graph(synthesizer, hybrid_retriever, reranker)

    # Run evaluation
    print("\n  🔬 Running full evaluation...")
    results = run_full_evaluation(benchmark, hybrid_retriever, graph, llm_client)

    # Generate report
    report = generate_eval_report(results, OUTPUT_DIR)
    elapsed = time.time() - start

    print(f"\n  ⏱️  Evaluation completed in {elapsed:.1f}s")
    print(f"  📄 Report saved to {OUTPUT_DIR / 'eval_report.md'}")


def stage_api():
    """Stage 4: Start the FastAPI server."""
    import uvicorn
    from config.settings import API_HOST, API_PORT

    print("=" * 66)
    print("  STAGE 4: API SERVER")
    print("=" * 66)
    print(f"\n  🚀 Starting FastAPI server at http://{API_HOST}:{API_PORT}")
    print(f"  📖 Docs available at http://localhost:{API_PORT}/docs")
    print()

    uvicorn.run("src.api.app:app", host=API_HOST, port=API_PORT, reload=True)


def stage_demo():
    """
    Demo mode: Ingest papers + run sample queries.
    """
    print_banner()

    # Step 1: Ingest papers on synthetic tabular data
    queries = [
        "variational autoencoder tabular data generation",
        "generative adversarial network synthetic data",
        "diffusion model tabular data",
    ]

    print("🔬 DEMO MODE: Ingesting papers across multiple topics\n")

    vector_store, bm25 = None, None
    for q in queries:
        print(f"\n{'━' * 66}")
        print(f"  Ingesting papers for: '{q}'")
        print(f"{'━' * 66}")
        vs, b = stage_ingest(q, max_results=10)
        vector_store = vs
        bm25 = b

    # Step 2: Run sample queries
    sample_questions = [
        "What are the main approaches for synthetic tabular data generation?",
        "How do VAEs compare to GANs for generating tabular data?",
        "What are the limitations of diffusion models for tabular data?",
    ]

    print(f"\n{'━' * 66}")
    print(f"  Running sample research queries")
    print(f"{'━' * 66}")

    for q in sample_questions:
        stage_query(q, vector_store=vector_store, bm25=bm25)
        print()


def main():
    """Parse arguments and run the appropriate stage."""
    parser = argparse.ArgumentParser(
        description="Agentic Scientific Literature Intelligence System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_pipeline.py --stage ingest --query "transformer attention mechanism"
  python run_pipeline.py --stage query --question "How does self-attention work?"
  python run_pipeline.py --stage evaluate
  python run_pipeline.py --stage api
  python run_pipeline.py --stage demo
        """,
    )

    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["ingest", "query", "evaluate", "api", "demo"],
        help="Pipeline stage to run.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default="variational autoencoder tabular data generation",
        help="ArXiv search query (for 'ingest' stage).",
    )
    parser.add_argument(
        "--question",
        type=str,
        default="What are the main approaches for synthetic tabular data generation?",
        help="Research question (for 'query' stage).",
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=30,
        help="Max papers to download (for 'ingest' stage).",
    )

    args = parser.parse_args()

    print_banner()

    if args.stage == "ingest":
        stage_ingest(args.query, max_results=args.max_results)
    elif args.stage == "query":
        stage_query(args.question)
    elif args.stage == "evaluate":
        stage_evaluate()
    elif args.stage == "api":
        stage_api()
    elif args.stage == "demo":
        stage_demo()


if __name__ == "__main__":
    main()
