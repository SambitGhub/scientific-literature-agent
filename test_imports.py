"""Quick import test for all modules."""
import sys
sys.path.insert(0, '.')
sys.stdout.reconfigure(encoding='utf-8')

errors = []

def test_import(name, import_fn):
    try:
        import_fn()
        print(f"  [OK] {name}")
    except Exception as e:
        print(f"  [FAIL] {name}: {e}")
        errors.append((name, str(e)))

print("=" * 50)
print("  MODULE IMPORT TEST")
print("=" * 50)

test_import("config.settings", lambda: __import__('config.settings', fromlist=['settings']))
test_import("ingestion.arxiv_fetcher", lambda: __import__('src.ingestion.arxiv_fetcher', fromlist=['search_papers']))
test_import("ingestion.pdf_parser", lambda: __import__('src.ingestion.pdf_parser', fromlist=['parse_paper']))
test_import("ingestion.chunker", lambda: __import__('src.ingestion.chunker', fromlist=['chunk_paper']))
test_import("retrieval.embeddings", lambda: __import__('src.retrieval.embeddings', fromlist=['EmbeddingEngine']))
test_import("retrieval.vector_store", lambda: __import__('src.retrieval.vector_store', fromlist=['VectorStore']))
test_import("retrieval.bm25_retriever", lambda: __import__('src.retrieval.bm25_retriever', fromlist=['BM25Retriever']))
test_import("retrieval.hybrid_retriever", lambda: __import__('src.retrieval.hybrid_retriever', fromlist=['HybridRetriever']))
test_import("retrieval.reranker", lambda: __import__('src.retrieval.reranker', fromlist=['Reranker']))
test_import("generation.llm_client", lambda: __import__('src.generation.llm_client', fromlist=['LLMClient']))
test_import("generation.prompts", lambda: __import__('src.generation.prompts', fromlist=['ROUTER_PROMPT']))
test_import("generation.synthesizer", lambda: __import__('src.generation.synthesizer', fromlist=['Synthesizer']))
test_import("agents.state", lambda: __import__('src.agents.state', fromlist=['ResearchState']))
test_import("agents.nodes", lambda: __import__('src.agents.nodes', fromlist=['create_route_query_node']))
test_import("agents.graph", lambda: __import__('src.agents.graph', fromlist=['build_research_graph']))
test_import("evaluation.retrieval_metrics", lambda: __import__('src.evaluation.retrieval_metrics', fromlist=['recall_at_k']))
test_import("evaluation.benchmark", lambda: __import__('src.evaluation.benchmark', fromlist=['BenchmarkDataset']))

print()
if errors:
    print(f"  FAILED: {len(errors)} module(s)")
    for name, err in errors:
        print(f"    - {name}: {err}")
else:
    print("  ALL 17 MODULES LOADED SUCCESSFULLY!")
print("=" * 50)
