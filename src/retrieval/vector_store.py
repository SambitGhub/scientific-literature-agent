import chromadb
from typing import List, Dict, Any, Optional
import logging
import sys
from pathlib import Path
import uuid

sys.path.append(str(Path(__file__).resolve().parent.parent.parent))
from config import settings
from src.retrieval.embeddings import EmbeddingEngine

logger = logging.getLogger(__name__)

class VectorStore:
    def __init__(self, collection_name: str = None, embedding_engine: EmbeddingEngine = None):
        self.collection_name = collection_name or settings.CHROMA_COLLECTION_NAME
        self.client = chromadb.PersistentClient(path=str(settings.CHROMA_DIR))
        self.embedding_engine = embedding_engine or EmbeddingEngine()
        
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": settings.CHROMA_DISTANCE_METRIC}
        )

    def index_chunks(self, chunks: List[Dict[str, Any]]):
        """Embed and upsert chunks with metadata."""
        if not chunks:
            return

        texts = [chunk.get("text", "") for chunk in chunks]
        embeddings = self.embedding_engine.embed_texts(texts).tolist()
        
        ids = [chunk.get("chunk_id", str(uuid.uuid4())) for chunk in chunks]
        
        metadatas = []
        for chunk in chunks:
            meta = {
                "paper_id": chunk.get("paper_id", ""),
                "title": chunk.get("title", ""),
                "section": chunk.get("section", ""),
                "year": chunk.get("year", ""),
                "authors": chunk.get("authors", "")
            }
            meta = {k: str(v) for k, v in meta.items() if v is not None}
            metadatas.append(meta)
            
        self.collection.upsert(
            documents=texts,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids
        )
        logger.info(f"Indexed {len(chunks)} chunks into {self.collection_name}")

    def query(self, query_text: str, top_k: int = None, where_filter: Dict = None) -> List[Dict[str, Any]]:
        """Dense vector search with optional metadata filtering."""
        top_k = top_k or settings.DENSE_TOP_K
        query_embedding = self.embedding_engine.embed_query(query_text).tolist()
        
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=where_filter,
            include=["documents", "metadatas", "distances"]
        )
        
        out = []
        if results["documents"] and results["documents"][0]:
            for i in range(len(results["documents"][0])):
                doc = {
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                    "score": 1.0 - results["distances"][0][i],
                    "id": results["ids"][0][i]
                }
                out.append(doc)
        return out

    def get_collection_stats(self) -> Dict[str, Any]:
        """Return count, unique papers, sections coverage."""
        count = self.collection.count()
        results = self.collection.get(include=["metadatas"])
        metadatas = results.get("metadatas", [])
        
        unique_papers = set()
        sections_coverage = set()
        for m in metadatas:
            if m and "paper_id" in m:
                unique_papers.add(m["paper_id"])
            if m and "section" in m:
                sections_coverage.add(m["section"])
                
        return {
            "total_chunks": count,
            "unique_papers": len(unique_papers),
            "sections_coverage": list(sections_coverage)
        }

    def delete_collection(self):
        """Reset the collection."""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": settings.CHROMA_DISTANCE_METRIC}
        )
        logger.info(f"Deleted and recreated collection {self.collection_name}")

    def paper_exists(self, paper_id: str) -> bool:
        """Check if a paper is already indexed."""
        results = self.collection.get(
            where={"paper_id": paper_id},
            limit=1
        )
        return len(results["ids"]) > 0

if __name__ == "__main__":
    vs = VectorStore()
    print("VectorStore initialized.")
