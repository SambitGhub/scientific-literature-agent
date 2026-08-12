from typing import List, Dict, Any
import logging
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import settings
from src.retrieval.vector_store import VectorStore
from src.retrieval.bm25_retriever import BM25Retriever

logger = logging.getLogger(__name__)

class HybridRetriever:
    def __init__(self, vector_store: VectorStore, bm25: BM25Retriever, alpha: float = None):
        self.vector_store = vector_store
        self.bm25 = bm25
        self.alpha = alpha if alpha is not None else settings.HYBRID_ALPHA

    def reciprocal_rank_fusion(self, dense_results: List[Dict], bm25_results: List[Dict], k: int = None) -> List[Dict]:
        """
        Implement RRF (Reciprocal Rank Fusion).
        
        Formula:
        RRF(d) = sum(1 / (k + rank(d))) for each ranker, where d is the document and k is a smoothing constant.
        
        Args:
            dense_results: Results from dense retriever.
            bm25_results: Results from BM25 sparse retriever.
            k: Smoothing constant.
        """
        k = k or settings.RRF_K
        
        rrf_scores = {}
        document_map = {}
        
        for rank, doc in enumerate(dense_results, 1):
            doc_id = doc.get("id") or doc.get("chunk_id", str(hash(doc.get("text", ""))))
            document_map[doc_id] = doc
            rrf_scores[doc_id] = 1.0 / (k + rank)
            
        for rank, doc in enumerate(bm25_results, 1):
            doc_id = doc.get("id") or doc.get("chunk_id", str(hash(doc.get("text", ""))))
            if doc_id not in document_map:
                document_map[doc_id] = doc
                rrf_scores[doc_id] = 0.0
            rrf_scores[doc_id] += 1.0 / (k + rank)
            
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        
        final_results = []
        for doc_id, score in sorted_docs:
            doc = document_map[doc_id].copy()
            doc["rrf_score"] = score
            final_results.append(doc)
            
        return final_results

    def search(self, query: str, top_k: int = None, method: str = 'rrf') -> List[Dict[str, Any]]:
        """
        Hybrid search combining dense and sparse retrieval.
        method='rrf' uses Reciprocal Rank Fusion.
        method='weighted' uses weighted linear combination of normalized scores.
        """
        top_k = top_k or settings.HYBRID_TOP_K
        
        dense_results = self.vector_store.query(query, top_k=top_k)
        bm25_results = self.bm25.search(query, top_k=top_k)
        
        if method == 'rrf':
            fused = self.reciprocal_rank_fusion(dense_results, bm25_results)
            return fused[:top_k]
        elif method == 'weighted':
            scores = {}
            docs = {}
            for doc in dense_results:
                did = doc.get("id")
                docs[did] = doc
                scores[did] = doc.get("score", 0.0) * self.alpha
                
            for doc in bm25_results:
                did = doc.get("id", str(hash(doc.get("text",""))))
                if did not in docs:
                    docs[did] = doc
                    scores[did] = 0.0
                scores[did] += doc.get("bm25_score", 0.0) * (1.0 - self.alpha)
                
            sorted_docs = sorted(scores.items(), key=lambda x: x[1], reverse=True)
            res = [docs[did] for did, score in sorted_docs[:top_k]]
            return res
        else:
            raise ValueError(f"Unknown fusion method: {method}")

if __name__ == "__main__":
    vs = VectorStore()
    bm = BM25Retriever()
    hybrid = HybridRetriever(vs, bm)
    print("Hybrid retriever initialized.")
