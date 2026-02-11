# Evaluation Module

This module provides comprehensive evaluation tools for The Sentinel system.

## Components

### 1. **Metrics** (`metrics.py`)
- **Answer Quality Metrics**: Completeness, relevance, factual density
- **Retrieval Metrics**: Precision@k, Recall@k, MRR
- **Hallucination Metrics**: Verification accuracy, hallucination rate
- **System Metrics**: Aggregate scores across multiple queries

### 2. **Benchmark Dataset** (`benchmark.py`)
- 15+ curated test queries
- Multiple categories: treatment, diagnosis, drug_info, summary
- Difficulty levels: easy, medium, hard
- Edge cases and out-of-scope queries

### 3. **Evaluator** (`evaluator.py`)
- Runs benchmark queries through the system
- Generates comprehensive performance reports
- Calculates aggregate metrics
- Saves results to JSON

## Usage

### Quick Evaluation (5 queries)
```bash
python src/evaluation/evaluator.py --quick
```

### Full Benchmark
```bash
python src/evaluation/evaluator.py
```

### Specific Category
```bash
python src/evaluation/evaluator.py --category treatment
```

### Save Results
```bash
python src/evaluation/evaluator.py --save
```

## Metrics Explained

### Answer Quality
- **Completeness**: % of expected topics covered (0-1)
- **Relevance**: Keyword overlap with query (0-1)
- **Factual Density**: Facts per 100 words

### Retrieval Performance
- **Precision@k**: Relevant docs in top-k / k
- **Recall@k**: Relevant docs retrieved / total relevant
- **MRR**: Mean Reciprocal Rank of first relevant doc

### Verification
- **Confidence Score**: System's confidence in answer (0-1)
- **Supported Facts**: Facts verified from sources
- **Hallucination Rate**: Unsupported facts / total facts

### System-Level
- **Success Rate**:% of queries that generated answers
- **Verification Pass Rate**: % passing verification
- **Confidence Distribution**: High/Medium/Low breakdown

## Grading Scale

- **A (Excellent)**: ≥80% confidence, ≥90% success
- **B (Good)**: ≥70% confidence, ≥80% success  
- **C (Satisfactory)**: ≥60% confidence, ≥70% success
- **D (Needs Improvement)**: Below C threshold

## Example Output

```
[STATS] EVALUATION REPORT
======================================================================

[INFO] Overview:
   Total Queries: 15
   
[OK] Success Rates:
   Answer Generation: 93.3%
   Verification Pass: 86.7%
   
[RESULTS] Average Metrics:
   Confidence Score: 0.85 (85%)
   Documents Retrieved: 4.8
   Facts Extracted: 5.2
   
[TEST] Confidence Distribution:
   High (≥80%): 73.3%
   Medium (60-80%): 20.0%
   Low (<60%): 6.7%
   
 Overall Grade: A - Excellent
```

## Results Storage

Reports are saved to `src/evaluation/results/` as JSON files with timestamps.

## Adding Custom Benchmarks

Add new test cases to `benchmark.py`:

```python
BenchmarkQuery(
    query="Your question here",
    category="treatment",  # or diagnosis, drug_info, summary
    expected_topics=["topic1", "topic2"],
    relevant_patient_ids=[],
    difficulty="medium",  # easy, medium, hard
    expected_confidence="high",  # high, medium, low
    notes="What this tests"
)
```

## Individual Metric Testing

```python
from evaluation.metrics import AnswerQualityMetrics

answer = "Metformin is recommended..."
query = "What treatment for diabetes?"
topics = ["metformin", "lifestyle"]

completeness = AnswerQualityMetrics.calculate_completeness(answer, topics)
relevance = AnswerQualityMetrics.calculate_relevance(answer, query)
```

---

**Last Updated**: After Phase 6 implementation
