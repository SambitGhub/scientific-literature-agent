import logging
from typing import Dict, Any
from langgraph.graph import StateGraph, START, END

from src.agents.state import ResearchState
from src.agents import nodes
from config import settings

logger = logging.getLogger(__name__)

def build_research_graph(synthesizer, hybrid_retriever, reranker):
    """
    Build a LangGraph workflow for the scientific literature agent.
    """
    
    # Initialize the graph
    workflow = StateGraph(ResearchState)
    
    # Add nodes
    workflow.add_node("route_query", nodes.create_route_query_node(synthesizer))
    workflow.add_node("retrieve_documents", nodes.create_retrieve_documents_node(hybrid_retriever, reranker))
    workflow.add_node("grade_documents", nodes.create_grade_documents_node(synthesizer))
    workflow.add_node("rewrite_query", nodes.create_rewrite_query_node(synthesizer))
    workflow.add_node("generate_answer", nodes.create_generate_answer_node(synthesizer))
    workflow.add_node("check_hallucination", nodes.create_check_hallucination_node(synthesizer))
    
    # Add edges
    workflow.add_edge(START, "route_query")
    workflow.add_edge("route_query", "retrieve_documents")
    workflow.add_edge("retrieve_documents", "grade_documents")
    
    # Conditional edge from grade_documents
    def grade_documents_condition(state: ResearchState) -> str:
        graded_chunks = state.get("graded_chunks", [])
        iteration_count = state.get("iteration_count", 0)
        
        if len(graded_chunks) >= settings.MIN_RELEVANT_CHUNKS:
            return "generate_answer"
        elif iteration_count < settings.MAX_RETRIEVAL_ITERATIONS:
            return "rewrite_query"
        else:
            return "generate_answer"
            
    workflow.add_conditional_edges(
        "grade_documents",
        grade_documents_condition,
        {
            "generate_answer": "generate_answer",
            "rewrite_query": "rewrite_query"
        }
    )
    
    workflow.add_edge("rewrite_query", "retrieve_documents")
    workflow.add_edge("generate_answer", "check_hallucination")
    
    # Conditional edge from check_hallucination
    def check_hallucination_condition(state: ResearchState) -> str:
        """Pure routing function — no state mutations allowed here."""
        is_grounded = state.get("hallucination_check", False)
        retries = state.get("generation_retries", 0)
        
        if is_grounded:
            return "end"
        elif retries < settings.MAX_GENERATION_RETRIES:
            return "generate_answer"
        else:
            return "end"
            
    workflow.add_conditional_edges(
        "check_hallucination",
        check_hallucination_condition,
        {
            "end": END,
            "generate_answer": "generate_answer"
        }
    )
    
    # Compile the graph
    app = workflow.compile()
    return app

def run_research_query(graph, query: str) -> Dict[str, Any]:
    """Execute the graph on a query."""
    initial_state = {
        "query": query,
        "query_type": "",
        "rewritten_query": "",
        "retrieved_chunks": [],
        "graded_chunks": [],
        "generation": "",
        "citations": [],
        "hallucination_check": False,
        "answer_relevant": False,
        "iteration_count": 0,
        "generation_retries": 0,
        "error": None
    }
    
    # Run the graph
    final_state = graph.invoke(initial_state)
    return final_state

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    
    # Mock classes for testing
    class MockSynthesizer:
        def route_query(self, query): return {"query_type": "factual"}
        def grade_relevance(self, query, chunk): return {"relevant": "yes"}
        def rewrite_query(self, query): return query
        def synthesize_answer(self, query, chunks): return {"answer": "Mock Answer", "citations": []}
        def grade_hallucination(self, chunks, answer): return {"grounded": "yes"}
        
    class MockRetriever:
        def search(self, query, top_k): return [{"text": "Mock text"}]
        
    app = build_research_graph(MockSynthesizer(), MockRetriever(), None)
    
    print("Testing graph execution...")
    result = run_research_query(app, "What is attention?")
    print("\nFinal State Generation:", result.get("generation"))
