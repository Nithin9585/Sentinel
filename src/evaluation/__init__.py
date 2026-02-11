"""
Evaluation module for The Sentinel.

Provides metrics, benchmarks, and evaluation tools for assessing system performance.
"""

from .metrics import (
    AnswerQualityMetrics,
    RetrievalMetrics,
    HallucinationMetrics,
    SystemMetrics,
    EvaluationResult
)

from .benchmark import (
    BenchmarkQuery,
    BENCHMARK_QUERIES,
    get_queries_by_category,
    get_queries_by_difficulty,
    get_benchmark_stats
)

__all__ = [
    'AnswerQualityMetrics',
    'RetrievalMetrics',
    'HallucinationMetrics',
    'SystemMetrics',
    'EvaluationResult',
    'BenchmarkQuery',
    'BENCHMARK_QUERIES',
    'get_queries_by_category',
    'get_queries_by_difficulty',
    'get_benchmark_stats'
]
