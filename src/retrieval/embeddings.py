import numpy as np
import pandas as pd
from typing import List, Dict, Any
import logging
from tqdm import tqdm
from sentence_transformers import SentenceTransformer
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import settings

logger = logging.getLogger(__name__)

class EmbeddingEngine:
    """
    Wraps sentence-transformers for embedding generation and comparison.
    """
    def __init__(self, model_name: str = None):
        """Initialize the embedding engine with a specific model."""
        self.model_name = model_name or settings.DEFAULT_EMBEDDING_MODEL
        logger.info(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)
        
    def embed_texts(self, texts: List[str], batch_size: int = 32, show_progress: bool = True) -> np.ndarray:
        """Batch embed a list of texts."""
        return self.model.encode(texts, batch_size=batch_size, show_progress_bar=show_progress)

    def embed_query(self, query: str) -> np.ndarray:
        """Embed a single query."""
        return self.model.encode(query, show_progress_bar=False)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Compute cosine similarity between two 1D arrays.
        Formula: dot(a, b) / (norm(a) * norm(b))
        """
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

def compare_embedding_models(queries: List[str], corpus: List[str], relevant_docs: Dict[int, List[int]]) -> pd.DataFrame:
    """
    Run comparison experiment across models in config.EMBEDDING_MODELS, 
    computing Recall@K for each.
    """
    results = []
    
    for model_key, model_name in settings.EMBEDDING_MODELS.items():
        logger.info(f"Evaluating {model_name}...")
        engine = EmbeddingEngine(model_name)
        
        corpus_embeddings = engine.embed_texts(corpus, show_progress=False)
        query_embeddings = engine.embed_texts(queries, show_progress=False)
        
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(query_embeddings, corpus_embeddings)
        
        for k in settings.EVAL_K_VALUES:
            recalls = []
            for q_idx, rel_docs in relevant_docs.items():
                top_k_indices = np.argsort(sim_matrix[q_idx])[::-1][:k]
                hits = sum(1 for idx in top_k_indices if idx in rel_docs)
                recall = hits / len(rel_docs) if len(rel_docs) > 0 else 0
                recalls.append(recall)
                
            results.append({
                "Model": model_key,
                "Recall@K": k,
                "Score": np.mean(recalls)
            })
            
    return pd.DataFrame(results)

if __name__ == "__main__":
    engine = EmbeddingEngine()
    q = engine.embed_query("machine learning")
    doc = engine.embed_texts(["Artificial intelligence and machine learning models are useful."])[0]
    sim = engine.cosine_similarity(q, doc)
    print(f"Similarity: {sim:.4f}")
