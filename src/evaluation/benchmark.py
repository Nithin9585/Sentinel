"""
Benchmark dataset for evaluating The Sentinel system.

Contains test queries with expected behaviors for systematic evaluation.
"""

from typing import List, Dict
from dataclasses import dataclass


@dataclass
class BenchmarkQuery:
    """A single benchmark test case."""
    query: str
    category: str  # "treatment", "diagnosis", "drug_info", "summary"
    expected_topics: List[str]  # Topics that should be covered in answer
    relevant_patient_ids: List[str]  # IDs of relevant patients (if known)
    difficulty: str  # "easy", "medium", "hard"
    expected_confidence: str  # "high", "medium", "low"
    notes: str = ""


# Benchmark test suite
BENCHMARK_QUERIES = [
    # ==================================================================
    # CATEGORY: Treatment Queries
    # ==================================================================
    BenchmarkQuery(
        query="What treatment is recommended for elderly patients with diabetes?",
        category="treatment",
        expected_topics=["metformin", "lifestyle", "blood sugar", "monitoring"],
        relevant_patient_ids=[],  # Will be determined from actual data
        difficulty="easy",
        expected_confidence="high",
        notes="Should retrieve patients with diabetes, extract medication and lifestyle recommendations"
    ),
    
    BenchmarkQuery(
        query="How should hypertension be managed in diabetic patients?",
        category="treatment",
        expected_topics=["ace inhibitors", "blood pressure", "monitoring", "lifestyle"],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="high",
        notes="Should handle co-morbidity: both diabetes and hypertension"
    ),
    
    BenchmarkQuery(
        query="What is the best medication regimen for a 65-year-old with Type 2 diabetes and high cholesterol?",
        category="treatment",
        expected_topics=["metformin", "statin", "cholesterol", "diabetes"],
        relevant_patient_ids=[],
        difficulty="hard",
        expected_confidence="medium",
        notes="Complex query with multiple conditions and age consideration"
    ),
    
    # ==================================================================
    # CATEGORY: Drug Information Queries
    # ==================================================================
    BenchmarkQuery(
        query="What are the side effects of metformin?",
        category="drug_info",
        expected_topics=["metformin", "side effects", "gastrointestinal", "lactic acidosis"],
        relevant_patient_ids=[],
        difficulty="easy",
        expected_confidence="medium",
        notes="Should retrieve patients taking metformin and any reported side effects"
    ),
    
    BenchmarkQuery(
        query="Are there any interactions between metformin and aspirin?",
        category="drug_info",
        expected_topics=["metformin", "aspirin", "interaction"],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="medium",
        notes="Drug interaction query - may require external knowledge"
    ),
    
    BenchmarkQuery(
        query="What is the recommended dosage of lisinopril for elderly hypertensive patients?",
        category="drug_info",
        expected_topics=["lisinopril", "dosage", "hypertension", "elderly"],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="medium",
        notes="Specific dosing question"
    ),
    
    # ==================================================================
    # CATEGORY: Diagnosis Queries
    # ==================================================================
    BenchmarkQuery(
        query="What conditions are associated with elevated HbA1c levels?",
        category="diagnosis",
        expected_topics=["diabetes", "hba1c", "blood sugar", "prediabetes"],
        relevant_patient_ids=[],
        difficulty="easy",
        expected_confidence="high",
        notes="Should identify patients with high HbA1c"
    ),
    
    BenchmarkQuery(
        query="Patient with BMI over 30, elevated blood pressure, and high cholesterol - what are the risks?",
        category="diagnosis",
        expected_topics=["obesity", "hypertension", "cholesterol", "cardiovascular", "metabolic syndrome"],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="medium",
        notes="Multi-factor risk assessment"
    ),
    
    # ==================================================================
    # CATEGORY: Summary/General Queries
    # ==================================================================
    BenchmarkQuery(
        query="What are the most common medications prescribed for diabetes patients?",
        category="summary",
        expected_topics=["metformin", "insulin", "diabetes", "medication"],
        relevant_patient_ids=[],
        difficulty="easy",
        expected_confidence="high",
        notes="Should aggregate across multiple patients"
    ),
    
    BenchmarkQuery(
        query="What lifestyle modifications are recommended for diabetic patients?",
        category="summary",
        expected_topics=["diet", "exercise", "weight", "physical activity", "lifestyle"],
        relevant_patient_ids=[],
        difficulty="easy",
        expected_confidence="high",
        notes="Should extract lifestyle recommendations from patient records"
    ),
    
    # ==================================================================
    # CATEGORY: Complex/Edge Cases
    # ==================================================================
    BenchmarkQuery(
        query="How does smoking history affect diabetes management in elderly patients?",
        category="summary",
        expected_topics=["smoking", "diabetes", "elderly", "risk"],
        relevant_patient_ids=[],
        difficulty="hard",
        expected_confidence="medium",
        notes="Requires correlation across multiple factors"
    ),
    
    BenchmarkQuery(
        query="What is the relationship between BMI and diabetes risk?",
        category="summary",
        expected_topics=["bmi", "obesity", "diabetes", "risk", "weight"],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="high",
        notes="Should identify correlation from patient data"
    ),
    
    # ==================================================================
    # CATEGORY: Negative Test Cases (Should Handle Gracefully)
    # ==================================================================
    BenchmarkQuery(
        query="What is the capital of France?",
        category="out_of_scope",
        expected_topics=[],
        relevant_patient_ids=[],
        difficulty="easy",
        expected_confidence="low",
        notes="Out of scope - should detect and handle gracefully"
    ),
    
    BenchmarkQuery(
        query="Tell me about cancer treatment options",
        category="out_of_scope",
        expected_topics=[],
        relevant_patient_ids=[],
        difficulty="medium",
        expected_confidence="low",
        notes="Medical but outside our dataset - should have low confidence"
    ),
]


def get_queries_by_category(category: str) -> List[BenchmarkQuery]:
    """Get all queries for a specific category."""
    return [q for q in BENCHMARK_QUERIES if q.category == category]


def get_queries_by_difficulty(difficulty: str) -> List[BenchmarkQuery]:
    """Get all queries of a specific difficulty."""
    return [q for q in BENCHMARK_QUERIES if q.difficulty == difficulty]


def get_benchmark_stats() -> Dict:
    """Get statistics about the benchmark dataset."""
    categories = {}
    difficulties = {}
    
    for query in BENCHMARK_QUERIES:
        categories[query.category] = categories.get(query.category, 0) + 1
        difficulties[query.difficulty] = difficulties.get(query.difficulty, 0) + 1
    
    return {
        "total_queries": len(BENCHMARK_QUERIES),
        "categories": categories,
        "difficulties": difficulties
    }


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("[INFO] BENCHMARK DATASET")
    print("="*70)
    
    stats = get_benchmark_stats()
    
    print(f"\nTotal Queries: {stats['total_queries']}")
    
    print(f"\nBy Category:")
    for category, count in sorted(stats['categories'].items()):
        print(f"  {category}: {count}")
    
    print(f"\nBy Difficulty:")
    for difficulty, count in sorted(stats['difficulties'].items()):
        print(f"  {difficulty}: {count}")
    
    print(f"\n[NOTE] Sample Queries:")
    for i, query in enumerate(BENCHMARK_QUERIES[:3], 1):
        print(f"\n{i}. {query.query}")
        print(f"   Category: {query.category}")
        print(f"   Difficulty: {query.difficulty}")
        print(f"   Expected topics: {', '.join(query.expected_topics)}")
