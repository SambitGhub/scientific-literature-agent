import json
from pathlib import Path
from typing import List, Dict
import random

from config import settings

class BenchmarkDataset:
    """
    Manages benchmark datasets for the scientific literature agent.
    """
    def __init__(self, path: Path = None):
        self.path = path or settings.BENCHMARKS_DIR / 'questions.json'
        self.questions: List[Dict] = []
        if self.path.exists():
            self.load()

    def load(self) -> List[Dict]:
        """Loads benchmark questions from JSON."""
        with open(self.path, 'r', encoding='utf-8') as f:
            self.questions = json.load(f)
        return self.questions

    def get_by_domain(self, domain: str) -> List[Dict]:
        """Filters questions by domain."""
        return [q for q in self.questions if q.get("domain") == domain]

    def get_by_difficulty(self, difficulty: str) -> List[Dict]:
        """Filters questions by difficulty."""
        return [q for q in self.questions if q.get("difficulty") == difficulty]

    def add_question(self, question: Dict):
        """Adds a new benchmark question."""
        self.questions.append(question)

    def save(self):
        """Saves questions to JSON."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, 'w', encoding='utf-8') as f:
            json.dump(self.questions, f, indent=4)

def create_sample_benchmark() -> List[Dict]:
    """Generates sample research questions across domains."""
    questions = []
    domains = ["Machine Learning", "Computer Vision", "NLP", "Mathematics"]
    difficulties = ["easy", "medium", "hard"]
    
    for i in range(1, 51):
        domain = random.choice(domains)
        questions.append({
            "id": f"q_{i}",
            "question": f"Sample question about {domain}?",
            "domain": domain,
            "difficulty": random.choice(difficulties),
            "ground_truth_paper_keywords": [f"{domain.lower()} paper"],
            "expected_concepts": [f"concept_{i}"],
            "expected_answer_keywords": [f"keyword_{i}"]
        })
    return questions

if __name__ == "__main__":
    ds = BenchmarkDataset()
    if not ds.path.exists():
        samples = create_sample_benchmark()
        for s in samples:
            ds.add_question(s)
        ds.save()
        print(f"Created sample benchmark at {ds.path}")
    else:
        print(f"Benchmark already exists with {len(ds.questions)} questions.")
