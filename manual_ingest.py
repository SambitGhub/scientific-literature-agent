"""
Manually ingest pre-downloaded papers: parse, chunk, embed, index.
Bypasses ArXiv search API (which is rate-limited).
"""
import sys, json, time, logging
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8', errors='replace')

from pathlib import Path
from config import settings
from src.ingestion.pdf_parser import parse_paper
from src.ingestion.chunker import chunk_all_papers
from src.retrieval.embeddings import EmbeddingEngine
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("manual_ingest")

# Known paper metadata (for papers we downloaded by ID)
PAPER_METADATA = {
    "1907.00503": {"title": "Modeling Tabular data using Conditional GAN", "authors": ["Lei Xu", "Maria Skoularidou", "Alfredo Cuesta-Infante", "Kalyan Veeramachaneni"], "year": 2019},
    "2110.05679": {"title": "GOGGLE: Generative Modelling for Tabular Data by Learning Relational Structure", "authors": ["Tennison Liu", "Zhaozhi Qian", "Jeroen Berrevoets", "Mihaela van der Schaar"], "year": 2021},
    "2106.11959": {"title": "Score-based Generative Modeling through Stochastic Differential Equations", "authors": ["Yang Song", "Jascha Sohl-Dickstein", "Diederik P. Kingma", "Abhishek Kumar", "Stefano Ermon", "Ben Poole"], "year": 2021},
    "2005.00075": {"title": "Variational Autoencoders: A Review of Theory and Applications", "authors": ["Various Authors"], "year": 2020},
    "2312.06710": {"title": "TabDDPM: Modelling Tabular Data with Diffusion Models", "authors": ["Akim Kotelnikov", "Dmitry Baranchuk", "Ivan Rubachev", "Artem Babenko"], "year": 2023},
}

def main():
    start = time.time()
    papers_dir = settings.PAPERS_DIR
    pdf_files = list(papers_dir.glob("*.pdf"))
    print(f"\n  Found {len(pdf_files)} PDFs in {papers_dir}\n")

    # Step 1: Parse PDFs
    print("=" * 60)
    print("  STEP 1: Parsing PDFs into structured sections")
    print("=" * 60)
    parsed_papers = []
    for pdf_path in pdf_files:
        arxiv_id = pdf_path.stem
        meta = PAPER_METADATA.get(arxiv_id, {})
        try:
            parsed = parse_paper(pdf_path, arxiv_metadata={
                "arxiv_id": arxiv_id,
                "title": meta.get("title", arxiv_id),
                "authors": meta.get("authors", []),
                "published": str(meta.get("year", "")),
            })
            sections = list(parsed.get("sections", {}).keys())
            print(f"  [OK] {meta.get('title', arxiv_id)[:55]}...")
            print(f"       Sections: {', '.join(sections[:5])}")
            parsed_papers.append(parsed)
        except Exception as e:
            print(f"  [FAIL] {pdf_path.name}: {e}")

    print(f"\n  Parsed {len(parsed_papers)}/{len(pdf_files)} papers\n")

    # Save parsed papers
    processed_file = settings.PROCESSED_DIR / "parsed_papers.json"
    with open(processed_file, "w", encoding="utf-8") as f:
        json.dump(parsed_papers, f, indent=2, default=str)

    # Step 2: Chunk
    print("=" * 60)
    print("  STEP 2: Section-aware chunking")
    print("=" * 60)
    all_chunks = chunk_all_papers(parsed_papers)
    print(f"  Created {len(all_chunks)} chunks from {len(parsed_papers)} papers")

    # Save chunks
    chunks_file = settings.PROCESSED_DIR / "chunks.json"
    with open(chunks_file, "w", encoding="utf-8") as f:
        json.dump(all_chunks, f, indent=2, default=str)

    # Step 3: Embed and index
    print()
    print("=" * 60)
    print("  STEP 3: Embedding + ChromaDB + BM25 indexing")
    print("=" * 60)
    embedding_engine = EmbeddingEngine()
    vector_store = VectorStore(embedding_engine=embedding_engine)
    vector_store.index_chunks(all_chunks)

    bm25 = BM25Retriever()
    bm25.fit(all_chunks)
    bm25.save(settings.PROCESSED_DIR / "bm25_index.pkl")

    stats = vector_store.get_collection_stats()
    elapsed = time.time() - start

    print(f"\n{'=' * 60}")
    print(f"  INGESTION COMPLETE!")
    print(f"{'=' * 60}")
    print(f"  Papers parsed    : {len(parsed_papers)}")
    print(f"  Chunks indexed   : {stats.get('total_chunks', len(all_chunks))}")
    print(f"  Unique papers    : {stats.get('unique_papers', len(parsed_papers))}")
    print(f"  Time elapsed     : {elapsed:.1f}s")
    print(f"{'=' * 60}")

if __name__ == "__main__":
    main()
