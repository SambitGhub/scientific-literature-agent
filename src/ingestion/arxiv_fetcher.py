"""
Module for discovering and downloading papers from the ArXiv API.
"""

import json
import logging
import time
from pathlib import Path
from typing import List, Dict, Optional
import urllib.request
from urllib.error import HTTPError, URLError

import arxiv

from config import settings

logger = logging.getLogger(__name__)

def search_papers(query: str, max_results: int = None, categories: List[str] = None) -> List[Dict]:
    """
    Search ArXiv API and return a list of paper metadata dictionaries.
    
    Args:
        query: The search query string.
        max_results: Maximum number of results to fetch. Defaults to settings.ARXIV_MAX_RESULTS.
        categories: List of categories to filter by.
        
    Returns:
        List of dictionaries containing paper metadata.
    """
    max_results = max_results or settings.ARXIV_MAX_RESULTS
    
    if categories:
        # Construct category filter e.g., "cat:cs.LG OR cat:cs.AI"
        cat_query = " OR ".join([f"cat:{c}" for c in categories])
        query = f"({query}) AND ({cat_query})"
        
    client = arxiv.Client(
        page_size=10,
        delay_seconds=5.0,
        num_retries=5,
    )
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance if settings.ARXIV_SORT_BY == "relevance" else arxiv.SortCriterion.SubmittedDate
    )
    
    results = []
    try:
        for result in client.results(search):
            paper_meta = {
                "arxiv_id": result.entry_id.split('/')[-1],
                "title": result.title,
                "authors": [author.name for author in result.authors],
                "abstract": result.summary,
                "published": result.published.isoformat(),
                "categories": result.categories,
                "pdf_url": result.pdf_url
            }
            results.append(paper_meta)
    except Exception as e:
        logger.error(f"Error fetching from ArXiv: {e}")
        
    return results

def download_paper(arxiv_id: str, save_dir: Path = None) -> Optional[Path]:
    """
    Download a PDF from ArXiv to the specified directory.
    
    Args:
        arxiv_id: The ID of the paper on ArXiv (e.g., '1706.03762').
        save_dir: Directory to save the PDF. Defaults to settings.PAPERS_DIR.
        
    Returns:
        Path to the downloaded PDF file, or None if failed.
    """
    save_dir = save_dir or settings.PAPERS_DIR
    save_dir.mkdir(parents=True, exist_ok=True)
    
    file_path = save_dir / f"{arxiv_id.replace('/', '_')}.pdf"
    
    if file_path.exists():
        logger.info(f"File {file_path} already exists. Skipping download.")
        return file_path
        
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf"
    
    max_retries = 3
    base_delay = 2
    
    for attempt in range(max_retries):
        try:
            logger.info(f"Downloading {arxiv_id} from {pdf_url} (Attempt {attempt + 1}/{max_retries})")
            req = urllib.request.Request(pdf_url, headers={'User-Agent': 'Mozilla/5.0'})
            with urllib.request.urlopen(req) as response, open(file_path, 'wb') as out_file:
                out_file.write(response.read())
            logger.info(f"Successfully downloaded {arxiv_id} to {file_path}")
            # Be polite to the API
            time.sleep(1)
            return file_path
        except (HTTPError, URLError) as e:
            logger.warning(f"Failed to download {arxiv_id}: {e}")
            if attempt < max_retries - 1:
                sleep_time = base_delay * (2 ** attempt)
                logger.info(f"Retrying in {sleep_time} seconds...")
                time.sleep(sleep_time)
            else:
                logger.error(f"Max retries reached for {arxiv_id}.")
                return None
    return None

def load_paper_index(index_path: Path = None) -> List[Dict]:
    """
    Load the paper metadata index from a JSON file.
    
    Args:
        index_path: Path to the JSON index file. Defaults to settings.PROCESSED_DIR / "paper_index.json".
        
    Returns:
        List of paper metadata dictionaries.
    """
    index_path = index_path or (settings.PROCESSED_DIR / "paper_index.json")
    if index_path.exists():
        with open(index_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    return []

def save_paper_index(index: List[Dict], index_path: Path = None):
    """
    Save the paper metadata index to a JSON file.
    
    Args:
        index: List of paper metadata dictionaries.
        index_path: Path to the JSON index file.
    """
    index_path = index_path or (settings.PROCESSED_DIR / "paper_index.json")
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with open(index_path, 'w', encoding='utf-8') as f:
        json.dump(index, f, indent=4)

def bulk_download(query: str, max_results: int = None) -> List[Dict]:
    """
    Search and download multiple papers.
    
    Args:
        query: The search query string.
        max_results: Maximum number of papers to download.
        
    Returns:
        List of paper metadata with local file paths added.
    """
    papers = search_papers(query, max_results=max_results)
    
    downloaded_papers = []
    index = load_paper_index()
    existing_ids = {p['arxiv_id'] for p in index}
    
    for paper in papers:
        arxiv_id = paper['arxiv_id']
        file_path = download_paper(arxiv_id)
        
        if file_path:
            paper['local_path'] = str(file_path)
            downloaded_papers.append(paper)
            
            if arxiv_id not in existing_ids:
                index.append(paper)
                existing_ids.add(arxiv_id)
                
    save_paper_index(index)
    return downloaded_papers

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    logger.info("Testing ArXiv Fetcher...")
    
    query = "variational autoencoder tabular data"
    results = bulk_download(query, max_results=2)
    
    for res in results:
        logger.info(f"Title: {res['title']}")
        logger.info(f"Local Path: {res.get('local_path')}")
