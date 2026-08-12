import pickle
import logging
from pathlib import Path
from typing import List, Dict, Any
from rank_bm25 import BM25Okapi
import sys
import numpy as np

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import settings

logger = logging.getLogger(__name__)

class BM25Retriever:
    def __init__(self):
        self.bm25 = None
        self.chunks = []
        
    def _tokenize(self, text: str) -> List[str]:
        return text.lower().split()

    def fit(self, chunks: List[Dict[str, Any]]):
        """Build BM25 index from chunk texts."""
        if not chunks:
            return
            
        self.chunks = chunks
        tokenized_corpus = []
        for chunk in chunks:
            text = chunk.get("text", "")
            tokenized_corpus.append(self._tokenize(text))
            
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info(f"BM25 index built with {len(chunks)} chunks.")

    def search(self, query: str, top_k: int = None) -> List[Dict[str, Any]]:
        """Return top-k chunks by BM25 score with scores attached."""
        if self.bm25 is None or not self.chunks:
            return []
            
        top_k = top_k or settings.BM25_TOP_K
        tokenized_query = self._tokenize(query)
        scores = self.bm25.get_scores(tokenized_query)
        
        top_k_indices = np.argsort(scores)[::-1][:top_k]
        
        results = []
        for idx in top_k_indices:
            score = scores[idx]
            if score > 0:
                chunk = self.chunks[idx].copy()
                chunk["bm25_score"] = float(score)
                results.append(chunk)
                
        return results

    def save(self, path: Path):
        """Pickle-based persistence."""
        with open(path, "wb") as f:
            pickle.dump({"bm25": self.bm25, "chunks": self.chunks}, f)
        logger.info(f"BM25 index saved to {path}")

    def load(self, path: Path):
        """Load from pickle."""
        if not path.exists():
            logger.warning(f"Path {path} does not exist. Cannot load BM25.")
            return
        with open(path, "rb") as f:
            data = pickle.load(f)
            self.bm25 = data["bm25"]
            self.chunks = data["chunks"]
        logger.info(f"BM25 index loaded from {path}")

if __name__ == "__main__":
    retriever = BM25Retriever()
    retriever.fit([{"text": "BM25 is a bag-of-words retrieval function."}, {"text": "Transformers do dense retrieval."}])
    print(retriever.search("BM25 retrieval", top_k=1))
