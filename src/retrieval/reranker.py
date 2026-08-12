from typing import List, Dict, Any
import logging
from sentence_transformers import CrossEncoder
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import settings
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)

class Reranker:
    def __init__(self, model_name: str = None):
        self.model_name = model_name or settings.RERANKER_MODEL
        logger.info(f"Loading reranker model: {self.model_name}")
        self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, chunks: List[Dict[str, Any]], top_k: int = None) -> List[Dict[str, Any]]:
        """
        Score each (query, chunk_text) pair, sort by relevance, return top_k.
        Attach rerank_score to each chunk.
        """
        if not chunks:
            return []
            
        top_k = top_k or settings.RERANKER_TOP_K
        
        pairs = [[query, chunk.get("text", "")] for chunk in chunks]
        scores = self.model.predict(pairs)
        
        for i, chunk in enumerate(chunks):
            chunk["rerank_score"] = float(scores[i])
            
        reranked_chunks = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
        return reranked_chunks[:top_k]

def retrieve_and_rerank(query: str, vector_store: VectorStore, bm25: BM25Retriever, reranker: Reranker, top_k: int = 5) -> List[Dict[str, Any]]:
    """End-to-end: hybrid retrieve → rerank → return top-k."""
    from src.retrieval.hybrid_retriever import HybridRetriever
    
    hybrid = HybridRetriever(vector_store, bm25)
    
    hybrid_top_k = settings.HYBRID_TOP_K
    retrieved_chunks = hybrid.search(query, top_k=hybrid_top_k, method='rrf')
    
    final_chunks = reranker.rerank(query, retrieved_chunks, top_k=top_k)
    return final_chunks

if __name__ == "__main__":
    reranker = Reranker()
    chunks = [{"text": "Machine learning is a field of AI."}, {"text": "Cats are cute pets."}]
    res = reranker.rerank("What is ML?", chunks, top_k=1)
    print(res)
