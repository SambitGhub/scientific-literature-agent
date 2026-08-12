import logging
from typing import Dict, Any, Callable

from src.agents.state import ResearchState
from config import settings

logger = logging.getLogger(__name__)

def create_route_query_node(synthesizer) -> Callable:
    """Creates a node function for routing the query."""
    def route_query(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- ROUTE QUERY ---")
        query = state.get("query", "")
        route = synthesizer.route_query(query)
        return {"query_type": route.get("query_type", "factual")}
    return route_query

def create_retrieve_documents_node(hybrid_retriever, reranker) -> Callable:
    """Creates a node function for document retrieval."""
    def retrieve_documents(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- RETRIEVE DOCUMENTS ---")
        query = state.get("rewritten_query") or state.get("query")
        
        # In a full system, you might dispatch based on query_type.
        # Here we perform hybrid retrieval and reranking.
        # hybrid_retriever and reranker should be initialized components.
        
        try:
            # We assume hybrid_retriever has a search(query, top_k) method returning list of chunk dicts
            initial_chunks = hybrid_retriever.search(query, top_k=settings.HYBRID_TOP_K)
            
            # We assume reranker has a rerank(query, chunks, top_k) method
            if reranker and initial_chunks:
                reranked_chunks = reranker.rerank(query, initial_chunks, top_k=settings.RERANKER_TOP_K)
            else:
                reranked_chunks = initial_chunks[:settings.RERANKER_TOP_K]
                
            return {"retrieved_chunks": reranked_chunks}
        except Exception as e:
            logger.error(f"Retrieval failed: {e}")
            return {"retrieved_chunks": [], "error": str(e)}
            
    return retrieve_documents

def create_grade_documents_node(synthesizer) -> Callable:
    """Creates a node function for grading retrieved documents."""
    def grade_documents(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- GRADE DOCUMENTS ---")
        query = state.get("query")
        chunks = state.get("retrieved_chunks", [])
        
        graded_chunks = []
        for chunk in chunks:
            grade = synthesizer.grade_relevance(query, chunk)
            if grade.get("relevant", "no").lower() == "yes":
                graded_chunks.append(chunk)
                
        return {"graded_chunks": graded_chunks}
    return grade_documents

def create_rewrite_query_node(synthesizer) -> Callable:
    """Creates a node function for rewriting the query."""
    def rewrite_query(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- REWRITE QUERY ---")
        query = state.get("query")
        iteration_count = state.get("iteration_count", 0)
        
        rewritten = synthesizer.rewrite_query(query)
        
        return {
            "rewritten_query": rewritten,
            "iteration_count": iteration_count + 1
        }
    return rewrite_query

def create_generate_answer_node(synthesizer) -> Callable:
    """Creates a node function for generating an answer."""
    def generate_answer(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- GENERATE ANSWER ---")
        query = state.get("query")
        chunks = state.get("graded_chunks", [])
        
        if not chunks:
            # Fallback if no relevant chunks
            return {
                "generation": "I could not find relevant information in the literature to answer this query.",
                "citations": []
            }
            
        result = synthesizer.synthesize_answer(query, chunks)
        
        return {
            "generation": result.get("answer", ""),
            "citations": result.get("citations", [])
        }
    return generate_answer

def create_check_hallucination_node(synthesizer) -> Callable:
    """Creates a node function to check for hallucinations."""
    def check_hallucination(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- CHECK HALLUCINATION ---")
        chunks = state.get("graded_chunks", [])
        generation = state.get("generation", "")
        retries = state.get("generation_retries", 0)
        
        if not chunks or not generation:
            return {"hallucination_check": True}
            
        grade = synthesizer.grade_hallucination(chunks, generation)
        is_grounded = grade.get("grounded", "no").lower() == "yes"
        
        update = {
            "hallucination_check": is_grounded,
            "generation_retries": retries + (0 if is_grounded else 1),
        }
        
        # Add warning if we've exhausted retries and still not grounded
        if not is_grounded and (retries + 1) >= settings.MAX_GENERATION_RETRIES:
            update["generation"] = generation + "\n\nWarning: The system could not fully ground this answer in the provided evidence."
        
        return update
    return check_hallucination

def create_check_answer_relevance_node(synthesizer) -> Callable:
    """Creates a node function to check if the answer addresses the query."""
    def check_answer_relevance(state: ResearchState) -> Dict[str, Any]:
        logger.info("--- CHECK ANSWER RELEVANCE ---")
        query = state.get("query")
        generation = state.get("generation", "")
        
        if not generation:
            return {"answer_relevant": False}
            
        grade = synthesizer.grade_answer_relevance(query, generation)
        is_relevant = grade.get("relevant", "no").lower() == "yes"
        
        return {"answer_relevant": is_relevant}
    return check_answer_relevance
