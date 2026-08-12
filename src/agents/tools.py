import json
from typing import List, Dict, Any, Optional
from langchain_core.tools import tool
from config import settings

def create_paper_search_tool(arxiv_fetcher):
    """Returns a tool that searches ArXiv."""
    
    @tool
    def search_arxiv_papers(query: str, max_results: int = settings.ARXIV_MAX_RESULTS) -> str:
        """
        Search ArXiv for scientific papers matching the query.
        Returns a JSON string of a list of papers, where each paper has id, title, authors, summary, published date, and pdf_url.
        """
        try:
            papers = arxiv_fetcher.search(query, max_results=max_results)
            return json.dumps(papers, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    return search_arxiv_papers

def create_retrieval_tool(hybrid_retriever, reranker):
    """Returns a tool that does hybrid retrieval + reranking."""
    
    @tool
    def retrieve_relevant_chunks(query: str, top_k: int = settings.RERANKER_TOP_K) -> str:
        """
        Retrieve relevant document chunks from the local vector database using hybrid search and cross-encoder reranking.
        Returns a JSON string of a list of chunks, where each chunk has text, score, and metadata (including title and year).
        """
        try:
            initial_chunks = hybrid_retriever.search(query, top_k=settings.HYBRID_TOP_K)
            if reranker and initial_chunks:
                reranked_chunks = reranker.rerank(query, initial_chunks, top_k=top_k)
            else:
                reranked_chunks = initial_chunks[:top_k]
                
            return json.dumps(reranked_chunks, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    return retrieve_relevant_chunks

def create_summarizer_tool(synthesizer):
    """Returns a tool that summarizes a paper."""
    
    @tool
    def summarize_paper(paper_text: str) -> str:
        """
        Generate a structured summary of a scientific paper text. 
        Extracts Problem, Method, Dataset, Architecture, Experiments, Results, and Limitations.
        """
        try:
            # We mock "chunks" for the synthesizer
            chunks = [{"text": paper_text}]
            summary = synthesizer.summarize_paper(chunks)
            return json.dumps(summary, indent=2)
        except Exception as e:
            return json.dumps({"error": str(e)})

    return summarize_paper

def create_comparison_tool(synthesizer):
    """Returns a tool for paper comparison."""
    
    @tool
    def compare_papers(paper_data_json: str, comparison_axes_json: str) -> str:
        """
        Generate a multi-paper comparison table.
        paper_data_json: A JSON string mapping paper IDs to lists of chunk dicts.
        comparison_axes_json: A JSON string of a list of axes to compare on (e.g. '["Problem", "Results"]').
        Returns a markdown table comparing the papers.
        """
        try:
            paper_data = json.loads(paper_data_json)
            axes = json.loads(comparison_axes_json)
            comparison = synthesizer.compare_papers(paper_data, axes)
            return comparison
        except Exception as e:
            return f"Error generating comparison: {str(e)}"

    return compare_papers

def create_math_tool(synthesizer):
    """Returns a tool for equation explanation."""
    
    @tool
    def explain_math_equation(equation: str, context: str = "") -> str:
        """
        Break down a LaTeX equation, explain each term, and describe hyperparameter impacts.
        equation: The LaTeX equation string.
        context: Optional text context from the paper around the equation.
        """
        try:
            explanation = synthesizer.explain_equation(equation, context)
            return explanation
        except Exception as e:
            return f"Error explaining equation: {str(e)}"

    return explain_math_equation
