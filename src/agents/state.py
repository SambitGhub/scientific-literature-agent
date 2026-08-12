from typing import TypedDict, List, Dict, Any, Optional

class ResearchState(TypedDict):
    """
    LangGraph state schema for the research workflow.
    """
    query: str
    query_type: str
    rewritten_query: str
    retrieved_chunks: List[Dict[str, Any]]
    graded_chunks: List[Dict[str, Any]]
    generation: str
    citations: List[Dict[str, Any]]
    hallucination_check: bool
    answer_relevant: bool
    iteration_count: int
    generation_retries: int
    error: Optional[str]
