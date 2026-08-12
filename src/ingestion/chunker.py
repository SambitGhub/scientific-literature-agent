"""
Module for section-aware smart chunking of scientific papers.
"""

import re
import logging
from typing import List, Dict

from config import settings

logger = logging.getLogger(__name__)

def estimate_tokens(text: str) -> int:
    """
    Simple whitespace-based token estimation.
    Assuming roughly 1.3 tokens per word on average for English text.
    
    Args:
        text: The text to estimate tokens for.
        
    Returns:
        Estimated number of tokens.
    """
    words = text.split()
    return int(len(words) * 1.3)

def split_into_sentences(text: str) -> List[str]:
    """
    Split text into sentences, attempting to not split equations.
    """
    # A simple regex for sentence splitting that tries to keep sentences intact.
    # It splits on ., !, ? followed by whitespace or end of string.
    sentences = re.split(r'(?<=[.!?])\s+', text)
    return [s for s in sentences if s.strip()]

def chunk_text(text: str, chunk_size: int = None, chunk_overlap: int = None) -> List[str]:
    """
    Split text into chunks respecting sentence boundaries.
    
    Args:
        text: Text to chunk.
        chunk_size: Maximum tokens per chunk. Defaults to settings.CHUNK_SIZE.
        chunk_overlap: Token overlap between consecutive chunks. Defaults to settings.CHUNK_OVERLAP.
        
    Returns:
        List of text chunks.
    """
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP
    
    sentences = split_into_sentences(text)
    chunks = []
    
    current_chunk = []
    current_tokens = 0
    
    for sentence in sentences:
        sentence_tokens = estimate_tokens(sentence)
        
        if current_tokens + sentence_tokens > chunk_size and current_chunk:
            chunks.append(" ".join(current_chunk))
            
            # Backtrack for overlap
            overlap_tokens = 0
            overlap_chunk = []
            for s in reversed(current_chunk):
                s_tokens = estimate_tokens(s)
                if overlap_tokens + s_tokens <= chunk_overlap:
                    overlap_chunk.insert(0, s)
                    overlap_tokens += s_tokens
                else:
                    break
                    
            current_chunk = overlap_chunk
            current_tokens = overlap_tokens
            
        current_chunk.append(sentence)
        current_tokens += sentence_tokens
        
    if current_chunk:
        chunks.append(" ".join(current_chunk))
        
    return chunks

def chunk_paper(parsed_paper: Dict) -> List[Dict]:
    """
    Section-aware chunking for a parsed paper.
    
    Args:
        parsed_paper: Dictionary representing a parsed paper.
        
    Returns:
        List of dictionaries containing chunk text and metadata.
    """
    chunks = []
    paper_id = parsed_paper.get("paper_id", "")
    title = parsed_paper.get("title", "")
    authors = parsed_paper.get("authors", [])
    year = parsed_paper.get("year", "")
    
    chunk_index = 0
    
    for section_name, section_text in parsed_paper.get("sections", {}).items():
        if not section_text.strip():
            continue
            
        text_chunks = chunk_text(section_text)
        
        for text_chunk in text_chunks:
            n_tokens = estimate_tokens(text_chunk)
            if n_tokens < settings.MIN_CHUNK_SIZE:
                continue
                
            chunks.append({
                "paper_id": paper_id,
                "title": title,
                "section": section_name,
                "chunk_index": chunk_index,
                "authors": authors,
                "year": year,
                "text": text_chunk,
                "n_tokens": n_tokens
            })
            chunk_index += 1
            
    return chunks

def chunk_all_papers(parsed_papers: List[Dict]) -> List[Dict]:
    """
    Batch chunking for multiple papers.
    
    Args:
        parsed_papers: List of parsed paper dictionaries.
        
    Returns:
        List of all chunks across all papers.
    """
    all_chunks = []
    for paper in parsed_papers:
        all_chunks.extend(chunk_paper(paper))
    return all_chunks

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Testing Chunker...")
    
    dummy_paper = {
        "paper_id": "1234",
        "title": "Dummy Title",
        "authors": ["Author A"],
        "year": "2023",
        "sections": {
            "abstract": "This is an abstract. It has multiple sentences! " * 10,
            "introduction": "Intro starts here. Let's add some math $x^2 + y^2 = z^2$. And more text." * 20
        }
    }
    
    chunks = chunk_paper(dummy_paper)
    logger.info(f"Generated {len(chunks)} chunks.")
    if chunks:
        logger.info(f"First chunk tokens: {chunks[0]['n_tokens']}")
        logger.info(f"First chunk text snippet: {chunks[0]['text'][:100]}...")
