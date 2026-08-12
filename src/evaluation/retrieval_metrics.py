import math
from typing import List, Dict

def recall_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Computes Recall@K.
    
    Formula: Recall@K = |{relevant documents} ∩ {top K retrieved documents}| / |{relevant documents}|
    
    Args:
        retrieved_ids (List[str]): List of retrieved document IDs, ordered by relevance.
        relevant_ids (List[str]): List of ground-truth relevant document IDs.
        k (int): Number of top retrieved documents to consider.
        
    Returns:
        float: Recall@K score.
    """
    if not relevant_ids:
        return 0.0
    retrieved_k = retrieved_ids[:k]
    relevant_retrieved = set(retrieved_k).intersection(set(relevant_ids))
    return len(relevant_retrieved) / len(relevant_ids)

def precision_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Computes Precision@K.
    
    Formula: Precision@K = |{relevant documents} ∩ {top K retrieved documents}| / K
    
    Args:
        retrieved_ids (List[str]): List of retrieved document IDs.
        relevant_ids (List[str]): List of ground-truth relevant document IDs.
        k (int): Number of top retrieved documents to consider.
        
    Returns:
        float: Precision@K score.
    """
    if not retrieved_ids or k <= 0:
        return 0.0
    retrieved_k = retrieved_ids[:k]
    relevant_retrieved = set(retrieved_k).intersection(set(relevant_ids))
    return len(relevant_retrieved) / min(k, len(retrieved_ids))

def mean_reciprocal_rank(retrieved_ids_list: List[List[str]], relevant_ids_list: List[List[str]]) -> float:
    """
    Computes Mean Reciprocal Rank (MRR).
    
    Formula: MRR = (1 / |Q|) * sum_{i=1}^{|Q|} (1 / rank_i)
    where rank_i is the rank of the first relevant document for query i.
    
    Args:
        retrieved_ids_list (List[List[str]]): List of retrieved doc ID lists for each query.
        relevant_ids_list (List[List[str]]): List of relevant doc ID lists for each query.
        
    Returns:
        float: Mean Reciprocal Rank score.
    """
    if not retrieved_ids_list or not relevant_ids_list or len(retrieved_ids_list) != len(relevant_ids_list):
        return 0.0
    
    rr_sum = 0.0
    for retrieved_ids, relevant_ids in zip(retrieved_ids_list, relevant_ids_list):
        relevant_set = set(relevant_ids)
        for rank, doc_id in enumerate(retrieved_ids, 1):
            if doc_id in relevant_set:
                rr_sum += 1.0 / rank
                break
    return rr_sum / len(retrieved_ids_list)

def ndcg_at_k(retrieved_ids: List[str], relevant_ids: List[str], k: int) -> float:
    """
    Computes Normalized Discounted Cumulative Gain (NDCG) at K.
    
    Formula:
    DCG_K = sum_{i=1}^{K} rel_i / log2(i + 1)
    IDCG_K = sum_{i=1}^{min(K, |REL|)} 1 / log2(i + 1)
    NDCG_K = DCG_K / IDCG_K
    
    Args:
        retrieved_ids (List[str]): Retrieved doc IDs.
        relevant_ids (List[str]): Relevant doc IDs.
        k (int): Number of top docs.
        
    Returns:
        float: NDCG@K score.
    """
    if not retrieved_ids or not relevant_ids or k <= 0:
        return 0.0
    
    relevant_set = set(relevant_ids)
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in relevant_set:
            dcg += 1.0 / math.log2(i + 2)  # i is 0-indexed, rank is i+1, formula needs i+1+1
            
    idcg = 0.0
    for i in range(min(k, len(relevant_set))):
        idcg += 1.0 / math.log2(i + 2)
        
    return dcg / idcg if idcg > 0 else 0.0

def compute_all_retrieval_metrics(retrieved_ids: List[str], relevant_ids: List[str], k_values: List[int] = None) -> Dict:
    """
    Computes Recall@K, Precision@K, and NDCG@K for all configured K values.
    
    Args:
        retrieved_ids: Retrieved IDs.
        relevant_ids: Relevant IDs.
        k_values: Optional list of Ks. Uses config.EVAL_K_VALUES if not provided.
        
    Returns:
        Dict: Computed metrics.
    """
    from config import settings
    if k_values is None:
        k_values = settings.EVAL_K_VALUES
        
    metrics = {}
    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved_ids, relevant_ids, k)
        metrics[f"ndcg@{k}"] = ndcg_at_k(retrieved_ids, relevant_ids, k)
        
    return metrics

if __name__ == "__main__":
    ret = ["doc1", "doc2", "doc3", "doc4"]
    rel = ["doc2", "doc4"]
    print("Sample Retrieval Metrics:", compute_all_retrieval_metrics(ret, rel, [1, 2, 3, 4]))
    print("Sample MRR:", mean_reciprocal_rank([ret], [rel]))
