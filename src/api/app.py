from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import uvicorn
from contextlib import asynccontextmanager
import time
import logging

from config import settings

logger = logging.getLogger(__name__)

class QueryRequest(BaseModel):
    query: str
    top_k: int = 5
    include_sources: bool = True

class QueryResponse(BaseModel):
    answer: str
    citations: List[Dict]
    query_type: str
    retrieval_count: int
    processing_time: float

class IngestRequest(BaseModel):
    arxiv_query: Optional[str] = None
    arxiv_ids: Optional[List[str]] = None

class IngestResponse(BaseModel):
    papers_ingested: int
    papers_list: List[Dict]

class PaperInfo(BaseModel):
    paper_id: str
    title: str
    authors: str
    year: int
    sections: List[str]

class HealthResponse(BaseModel):
    status: str
    llm_available: bool
    papers_indexed: int
    embedding_model: str

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize vector store, BM25, embedding engine, LLM client, synthesizer, agent graph
    logger.info("Initializing API components...")
    yield
    logger.info("Shutting down API components...")

app = FastAPI(
    title=settings.API_TITLE,
    version=settings.API_VERSION,
    lifespan=lifespan
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/query", response_model=QueryResponse)
async def query_endpoint(req: QueryRequest):
    start_time = time.time()
    # Mocking agent graph execution
    return QueryResponse(
        answer="This is a grounded answer to your query.",
        citations=[{"id": "mock_id", "text": "mock text"}],
        query_type="factual",
        retrieval_count=req.top_k,
        processing_time=time.time() - start_time
    )

@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(req: IngestRequest):
    if not req.arxiv_query and not req.arxiv_ids:
        raise HTTPException(status_code=400, detail="Must provide either arxiv_query or arxiv_ids")
    # Mocking ingestion process
    return IngestResponse(
        papers_ingested=1,
        papers_list=[{"id": "mock_paper_id", "title": "Mock Title"}]
    )

@app.get("/papers", response_model=List[PaperInfo])
async def list_papers():
    # Mock list of indexed papers
    return [
        PaperInfo(
            paper_id="mock_paper_id",
            title="Mock Title",
            authors="Mock Author",
            year=2024,
            sections=["abstract", "introduction"]
        )
    ]

@app.post("/compare")
async def compare_endpoint(papers: List[str]):
    # Mock comparison
    return {"message": f"Comparing papers: {papers}"}

@app.get("/health", response_model=HealthResponse)
async def health_endpoint():
    return HealthResponse(
        status="healthy",
        llm_available=True,
        papers_indexed=10,
        embedding_model=settings.DEFAULT_EMBEDDING_MODEL
    )

if __name__ == "__main__":
    uvicorn.run(app, host=settings.API_HOST, port=settings.API_PORT)
