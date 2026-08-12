"""
Module for parsing PDF files into structured sections and extracting metadata.
"""

import re
import logging
from pathlib import Path
from typing import Dict, List, Optional
import pymupdf  # PyMuPDF

from config import settings

logger = logging.getLogger(__name__)

def extract_text(pdf_path: Path) -> str:
    """
    Extract full text from a PDF file using PyMuPDF.
    
    Args:
        pdf_path: Path to the PDF file.
        
    Returns:
        Extracted text as a string. Returns empty string if extraction fails.
    """
    text = ""
    try:
        with pymupdf.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text() + "\n"
    except Exception as e:
        logger.error(f"Failed to extract text from {pdf_path}: {e}")
    return text

def detect_sections(text: str) -> Dict[str, str]:
    """
    Split text into logical sections based on predefined regex patterns.
    
    Args:
        text: Full text of the paper.
        
    Returns:
        Dictionary mapping section names to their corresponding text content.
    """
    sections = {}
    lines = text.split('\n')
    
    current_section = "front_matter"
    sections[current_section] = []
    
    # Build a combined regex to check if a line matches any section header
    pattern_names = list(settings.SECTION_PATTERNS.keys())
    
    for line in lines:
        matched = False
        for sec_name, pattern in settings.SECTION_PATTERNS.items():
            if re.match(pattern, line.strip()):
                current_section = sec_name
                if current_section not in sections:
                    sections[current_section] = []
                matched = True
                break
        
        sections[current_section].append(line)
        
    # Join lines back together
    return {k: "\n".join(v).strip() for k, v in sections.items() if v}

def extract_equations(text: str) -> List[str]:
    """
    Find LaTeX equations in the text.
    
    Supports inline $...$, display $$...$$, and \\[...\\].
    
    Args:
        text: Text to search for equations.
        
    Returns:
        List of extracted equation strings.
    """
    equations = []
    # Match $$...$$
    display_math_1 = re.findall(r'\$\$(.*?)\$\$', text, re.DOTALL)
    equations.extend(display_math_1)
    
    # Match \[...\]
    display_math_2 = re.findall(r'\\\[(.*?)\\\]', text, re.DOTALL)
    equations.extend(display_math_2)
    
    # Match inline $...$ (avoiding matching things like $10 and $20)
    # Using a non-greedy match that does not span multiple paragraphs
    inline_math = re.findall(r'(?<!\$)\$(?!\$)(.*?)(?<!\$)\$(?!\$)', text)
    equations.extend([eq for eq in inline_math if eq.strip()])
    
    return [eq.strip() for eq in equations if eq.strip()]

def extract_metadata_from_text(text: str) -> Dict:
    """
    Attempt to extract title and authors from the first page text.
    This is a fallback if ArXiv metadata is not available.
    
    Args:
        text: Extracted text from the first page.
        
    Returns:
        Dictionary with extracted 'title' and 'authors'.
    """
    # Simple heuristic: First few non-empty lines are usually title and authors
    lines = [line.strip() for line in text.split('\n') if line.strip()]
    metadata = {"title": "Unknown Title", "authors": []}
    
    if lines:
        metadata["title"] = lines[0]
    if len(lines) > 1:
        # Just taking the second line as authors as a very rough heuristic
        metadata["authors"] = [lines[1]]
        
    return metadata

def parse_paper(pdf_path: Path, arxiv_metadata: Dict = None) -> Dict:
    """
    Full parsing pipeline.
    
    Args:
        pdf_path: Path to the PDF file.
        arxiv_metadata: Optional dictionary with ground-truth metadata.
        
    Returns:
        Structured dictionary representing the parsed paper.
    """
    text = extract_text(pdf_path)
    if not text.strip():
        logger.warning(f"No text extracted from {pdf_path}. Might be a scanned PDF or corrupted.")
    
    sections = detect_sections(text)
    equations = extract_equations(text)
    
    # Determine metadata
    paper_id = pdf_path.stem
    if arxiv_metadata:
        title = arxiv_metadata.get('title', "Unknown Title")
        authors = arxiv_metadata.get('authors', [])
        year = arxiv_metadata.get('published', "Unknown")[:4] if arxiv_metadata.get('published') else "Unknown"
    else:
        # Fallback extraction from the first 2000 chars
        meta = extract_metadata_from_text(text[:2000])
        title = meta['title']
        authors = meta['authors']
        year = "Unknown"
        
    return {
        "paper_id": paper_id,
        "title": title,
        "authors": authors,
        "year": year,
        "abstract": arxiv_metadata.get('abstract', sections.get('abstract', '')),
        "sections": sections,
        "equations": equations,
        "full_text": text,
        "source_path": str(pdf_path)
    }

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Testing PDF Parser...")
    
    sample_pdf = settings.PAPERS_DIR / "sample.pdf"
    if not sample_pdf.exists():
        logger.info(f"Please place a sample PDF at {sample_pdf} to test fully.")
    else:
        result = parse_paper(sample_pdf)
        logger.info(f"Parsed Title: {result['title']}")
        logger.info(f"Sections found: {list(result['sections'].keys())}")
        logger.info(f"Equations found: {len(result['equations'])}")
