import json
import logging
from typing import List, Dict, Any, Optional

from src.generation.llm_client import LLMClient
from src.generation import prompts
from config import settings

logger = logging.getLogger(__name__)

class Synthesizer:
    """
    Handles grounded generation, summarization, comparison, and evaluation using the LLMClient.
    """

    def __init__(self, llm_client: LLMClient):
        self.llm_client = llm_client

    def route_query(self, query: str) -> Dict[str, str]:
        """Classify the user query into a category."""
        response_format = {"query_type": "string", "reasoning": "string"}
        res = self.llm_client.generate_structured(
            prompt=query,
            system_prompt=prompts.ROUTER_PROMPT,
            response_format=response_format
        )
        # Default fallback
        if "query_type" not in res or res["query_type"] not in settings.QUERY_TYPES:
            res["query_type"] = "factual"
            res["reasoning"] = "Fallback due to parsing failure or invalid type."
        return res

    def grade_relevance(self, query: str, chunk: Dict[str, Any]) -> Dict[str, str]:
        """Grade if a chunk is relevant to the query."""
        chunk_text = chunk.get("text", "")
        prompt = prompts.RELEVANCE_GRADER_PROMPT.format(query=query, chunk=chunk_text)
        response_format = {"relevant": "string", "reasoning": "string"}
        res = self.llm_client.generate_structured(prompt=prompt, response_format=response_format)
        return res

    def rewrite_query(self, query: str) -> str:
        """Rewrite the query to improve retrieval."""
        prompt = prompts.QUERY_REWRITER_PROMPT.format(query=query)
        return self.llm_client.generate(prompt=prompt).strip()

    def summarize_paper(self, paper_chunks: List[Dict[str, Any]]) -> Dict[str, str]:
        """Generate a structured summary of a paper given its chunks."""
        paper_text = "\n\n".join([chunk.get("text", "") for chunk in paper_chunks])
        # Truncate text if it's too long to avoid exceeding context window
        max_chars = 15000
        if len(paper_text) > max_chars:
            paper_text = paper_text[:max_chars] + "... [truncated]"
            
        prompt = prompts.PAPER_SUMMARIZER_PROMPT.format(paper_text=paper_text)
        response_format = {
            "Problem": "string",
            "Method": "string",
            "Dataset": "string",
            "Architecture": "string",
            "Experiments": "string",
            "Results": "string",
            "Limitations": "string"
        }
        res = self.llm_client.generate_structured(prompt=prompt, response_format=response_format)
        return res

    def synthesize_answer(self, query: str, evidence_chunks: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a grounded answer with citations."""
        evidence_text = ""
        citations = []
        seen_titles = set()
        
        for i, chunk in enumerate(evidence_chunks):
            title = chunk.get("title") or chunk.get("metadata", {}).get("title", "Unknown Title")
            year = chunk.get("year") or chunk.get("metadata", {}).get("year", "Unknown Year")
            text = chunk.get("text", "")
            
            evidence_text += f"Source {i+1} [{title}, {year}]:\n{text}\n\n"
            
            if title not in seen_titles:
                citations.append({"title": title, "year": year})
                seen_titles.add(title)
                
        prompt = prompts.SYNTHESIS_PROMPT.format(query=query, evidence=evidence_text)
        answer = self.llm_client.generate(prompt=prompt)
        
        return {
            "answer": answer,
            "citations": citations,
            "sources_used": len(citations)
        }

    def compare_papers(self, paper_chunks_by_id: Dict[str, List[Dict[str, Any]]], comparison_axes: Optional[List[str]] = None) -> str:
        """Generate a multi-paper comparison table."""
        if not comparison_axes:
            comparison_axes = ["Problem", "Methodology", "Key Results"]
            
        axes_str = ", ".join(comparison_axes)
        
        paper_data_str = ""
        for paper_id, chunks in paper_chunks_by_id.items():
            title = (chunks[0].get("title") or chunks[0].get("metadata", {}).get("title", paper_id)) if chunks else paper_id
            year = (chunks[0].get("year") or chunks[0].get("metadata", {}).get("year", "Unknown")) if chunks else "Unknown"
            
            paper_text = "\n".join([chunk.get("text", "") for chunk in chunks])
            if len(paper_text) > 5000:
                paper_text = paper_text[:5000] + "... [truncated]"
                
            paper_data_str += f"Paper: {title} ({year})\nContent:\n{paper_text}\n\n"
            
        prompt = prompts.COMPARISON_PROMPT.format(axes=axes_str, paper_data=paper_data_str)
        return self.llm_client.generate(prompt=prompt)

    def explain_equation(self, equation: str, context: str = '') -> str:
        """Break down and explain a LaTeX equation."""
        prompt = prompts.MATH_EXPLAINER_PROMPT.format(equation=equation, context=context)
        return self.llm_client.generate(prompt=prompt)

    def grade_hallucination(self, evidence_chunks: List[Dict[str, Any]], answer: str) -> Dict[str, Any]:
        """Check if the answer is grounded in the evidence."""
        evidence_text = "\n\n".join([chunk.get("text", "") for chunk in evidence_chunks])
        prompt = prompts.HALLUCINATION_GRADER_PROMPT.format(evidence=evidence_text, answer=answer)
        
        response_format = {
            "grounded": "yes/no",
            "problematic_claims": ["list", "of", "claims"]
        }
        res = self.llm_client.generate_structured(prompt=prompt, response_format=response_format)
        return res

    def grade_answer_relevance(self, query: str, answer: str) -> Dict[str, Any]:
        """Check if the answer addresses the question."""
        prompt = prompts.ANSWER_RELEVANCE_GRADER_PROMPT.format(query=query, answer=answer)
        response_format = {"relevant": "yes/no", "reasoning": "string"}
        res = self.llm_client.generate_structured(prompt=prompt, response_format=response_format)
        return res

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    client = LLMClient()
    synth = Synthesizer(client)
    if client.check_availability():
        print("Testing route_query...")
        route = synth.route_query("What dataset is used in Attention is All You Need?")
        print(route)
    else:
        print("Backend unavailable.")
