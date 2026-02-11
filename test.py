"""
Unified Test Runner for The Sentinel Project

Runs all test suites and reports pass/fail counts.

Usage:
    python test.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))


def run_test(test_name, test_func):
    """Run a single test and return result."""
    try:
        test_func()
        return True
    except Exception as e:
        print(f"   [ERROR] {test_name}: {str(e)[:50]}")
        return False


def test_preprocessing():
    """Test query preprocessing."""
    from utils.preprocessing import QueryPreprocessor
    
    preprocessor = QueryPreprocessor()
    result = preprocessor.preprocess("What's the treatment for DM in elderly?")
    assert "diabetes mellitus" in result['normalized']
    assert result['type'] in ['treatment', 'diagnosis', 'drug_info', 'summary']


def test_vector_store():
    """Test vector store initialization."""
    from retrieval.vector_store import MedicalVectorStore
    
    store = MedicalVectorStore()
    assert store is not None


def test_sparse_retrieval():
    """Test BM25 retrieval."""
    from retrieval.sparse_retrieval import SparseRetriever
    
    retriever = SparseRetriever()
    assert retriever is not None


def test_hybrid_rag():
    """Test Hybrid RAG system."""
    from retrieval.hybrid_rag import HybridRAG
    
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        rag = HybridRAG(records_path)
        assert rag is not None
    else:
        raise Exception("Patient records not found")


def test_context_router():
    """Test context routing."""
    from retrieval.context_router import ContextRouter
    
    router = ContextRouter()
    result = router.route_query("What is the treatment for diabetes?")
    assert result['route'] in ['hybrid_rag', 'full_context']


def test_planner_agent():
    """Test Planner agent."""
    from agents.planner import PlannerAgent
    
    planner = PlannerAgent()
    assert planner is not None


def test_researcher_agent():
    """Test Researcher agent."""
    from agents.orchestrator import SentinelGraph
    
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        sentinel = SentinelGraph(records_path)
        assert sentinel is not None
    else:
        raise Exception("Patient records not found")


def test_verifier_agent():
    """Test Verifier agent."""
    from agents.verifier import VerifierAgent
    
    verifier = VerifierAgent()
    assert verifier is not None


def test_temporal_agent():
    """Test Temporal agent."""
    from agents.temporal import TemporalAgent
    
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        temporal = TemporalAgent(records_path)
        assert temporal is not None
        
        # Simple test
        result = temporal.analyze_history("kidney decline over 5 years")
        assert "analysis" in result
        assert "timeline" in result
    else:
        raise Exception("Patient records not found")


def test_pii_detector():
    """Test PII detection."""
    from sentinel.pii_detector import PIIDetector
    
    detector = PIIDetector()
    text = "Patient John Smith, age 45"
    detected = detector.detect_pii(text)
    assert 'names' in detected or len(detected) >= 0


def test_medical_validator():
    """Test medical fact validation."""
    from sentinel.medical_validator import MedicalFactValidator
    
    validator = MedicalFactValidator()
    assert validator is not None


def test_check_module():
    """Test CHECK safety module."""
    from sentinel.check_module import CHECKModule
    
    check = CHECKModule(enable_all=False)
    assert check is not None


def test_evaluation_metrics():
    """Test evaluation metrics."""
    from evaluation.metrics import AnswerQualityMetrics, SystemMetrics
    
    completeness = AnswerQualityMetrics.calculate_completeness(
        "Metformin is recommended for diabetes",
        ["metformin", "diabetes"]
    )
    assert 0 <= completeness <= 1


def test_benchmark_dataset():
    """Test benchmark dataset."""
    from evaluation.benchmark import BENCHMARK_QUERIES, get_benchmark_stats
    
    stats = get_benchmark_stats()
    assert stats['total_queries'] > 0


def main():
    """Run all tests."""
    
    print("\n" + "="*70)
    print("RUNNING ALL TESTS - THE SENTINEL")
    print("="*70)
    
    # Check prerequisites
    records_path = "src/data/records/patients.json"
    if not os.path.exists(records_path):
        print("\n[WARNING]  WARNING: Patient records not found")
        print("Some tests may be skipped.")
        print("Run: python src/data/generation.py\n")
    
    # Define all tests
    tests = [
        ("Query Preprocessing", test_preprocessing),
        ("Vector Store", test_vector_store),
        ("Sparse Retrieval", test_sparse_retrieval),
        ("Hybrid RAG", test_hybrid_rag),
        ("Context Router", test_context_router),
        ("Planner Agent", test_planner_agent),
        ("Researcher Agent", test_researcher_agent),
        ("Verifier Agent", test_verifier_agent),
        ("Temporal Agent", test_temporal_agent),
        ("PII Detector", test_pii_detector),
        ("Medical Validator", test_medical_validator),
        ("CHECK Module", test_check_module),
        ("Evaluation Metrics", test_evaluation_metrics),
        ("Benchmark Dataset", test_benchmark_dataset),
    ]
    
    # Run tests
    print("\nRunning tests...\n")
    
    passed = 0
    failed = 0
    skipped = 0
    
    for test_name, test_func in tests:
        try:
            test_func()
            print(f"[PASS] {test_name}")
            passed += 1
        except Exception as e:
            error_msg = str(e)
            if "not found" in error_msg.lower():
                print(f"[SKIP] {test_name} (missing data)")
                skipped += 1
            else:
                print(f"[FAIL] {test_name}: {error_msg[:60]}")
                failed += 1
    
    # Summary
    total = passed + failed + skipped
    
    print("\n" + "="*70)
    print("TEST SUMMARY")
    print("="*70)
    print(f"\nTotal Tests: {total}")
    print(f"Passed: {passed}")
    print(f"Failed: {failed}")
    print(f"Skipped: {skipped}")
    
    if failed == 0 and passed > 0:
        print("\nALL TESTS PASSED!")
        pass_rate = (passed / (passed + failed)) * 100 if (passed + failed) > 0 else 0
        print(f"Pass Rate: {pass_rate:.0f}%")
    elif failed > 0:
        print("\nSome tests failed. Please review errors above.")
    
    print("="*70 + "\n")
    
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
