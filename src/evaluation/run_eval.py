import pandas as pd
from typing import List, Dict, Any
from pathlib import Path
import logging

from src.evaluation.benchmark import BenchmarkDataset
from src.evaluation.retrieval_metrics import compute_all_retrieval_metrics
from src.evaluation.generation_metrics import answer_relevance_score, faithfulness_score
from config import settings

logger = logging.getLogger(__name__)

def evaluate_retrieval(benchmark: BenchmarkDataset, retriever: Any, k_values: List[int]) -> pd.DataFrame:
    """Evaluates retrieval performance over benchmark questions."""
    results = []
    for q in benchmark.questions:
        # Mocking retriever behavior
        retrieved_ids = ["mock_doc_1", "mock_doc_2", "mock_doc_3"]
        ground_truth = q.get("ground_truth_paper_keywords", [])
        metrics = compute_all_retrieval_metrics(retrieved_ids, ground_truth, k_values)
        metrics["id"] = q["id"]
        results.append(metrics)
    return pd.DataFrame(results)

def evaluate_generation(benchmark: BenchmarkDataset, agent_graph: Any, llm_client: Any) -> pd.DataFrame:
    """Evaluates generation quality over benchmark questions."""
    results = []
    for q in benchmark.questions:
        # Mocking agent execution
        answer = "This is a mocked answer."
        evidence = ["mock_doc_1"]
        relevance = answer_relevance_score(q["question"], answer, llm_client)
        faithfulness = faithfulness_score(answer, evidence, llm_client)
        
        results.append({
            "id": q["id"],
            "relevance": relevance,
            "faithfulness": faithfulness["score"]
        })
    return pd.DataFrame(results)

def run_full_evaluation(benchmark: BenchmarkDataset, retriever: Any, agent_graph: Any, llm_client: Any) -> Dict:
    """Runs end-to-end evaluation."""
    ret_df = evaluate_retrieval(benchmark, retriever, settings.EVAL_K_VALUES)
    gen_df = evaluate_generation(benchmark, agent_graph, llm_client)
    return {"retrieval": ret_df, "generation": gen_df}

def generate_eval_report(results: Dict, output_dir: Path = None) -> str:
    """Generates a markdown report of evaluation results."""
    if output_dir is None:
        output_dir = settings.LOGS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "eval_report.md"
    
    report = "# Evaluation Report\n\n## Retrieval Metrics\n"
    report += results["retrieval"].mean(numeric_only=True).to_frame().T.to_markdown()
    report += "\n\n## Generation Metrics\n"
    report += results["generation"].mean(numeric_only=True).to_frame().T.to_markdown()
    
    with open(report_path, "w", encoding='utf-8') as f:
        f.write(report)
        
    return report

if __name__ == "__main__":
    print("Running evaluation pipeline (mocked)...")
    ds = BenchmarkDataset()
    res = run_full_evaluation(ds, None, None, None)
    rep = generate_eval_report(res)
    print("Report generated.")
