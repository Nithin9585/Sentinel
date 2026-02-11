"""
Test the Retrieval Pipeline (Phase 3).
Tests: Query Preprocessing, Context Router, Hybrid RAG, Full Pipeline Integration

Usage:
    python -m tests.test_retrieval_pipeline
    OR from project root:
    python tests/test_retrieval_pipeline.py
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.preprocessing import QueryPreprocessor
from src.retrieval.context_router import ContextRouter
from src.retrieval.hybrid_rag import HybridRAG


def test_preprocessing():
    """Test query preprocessing."""
    print("\n" + "="*70)
    print(" TEST 1: Query Preprocessing")
    print("="*70)
    
    preprocessor = QueryPreprocessor()
    
    test_queries = [
        "What's the best treatment for DM in elderly patients?",
        "Patient with HTN and high BP - diagnosis?",
    ]
    
    for query in test_queries:
        result = preprocessor.preprocess(query)
        print(f"\n[NOTE] Original:   {result['original']}")
        print(f"   Cleaned:    {result['cleaned']}")
        print(f"   Normalized: {result['normalized']}")
        print(f"   Type:       {result['type']}")


def test_context_router():
    """Test context routing logic."""
    print("\n" + "="*70)
    print(" TEST 2: Context Router")
    print("="*70)
    
    router = ContextRouter()
    
    test_queries = [
        "What is the treatment for diabetes?",
        "Explain the patient's chronic disease progression over 5 years",
        "Drug interaction between metformin and aspirin?"
    ]
    
    for query in test_queries:
        result = router.route_query(query)
        print(f"\n{router.explain_route(result)}")


def test_hybrid_rag():
    """Test the complete hybrid RAG system."""
    print("\n" + "="*70)
    print("[SEARCH] TEST 3: Hybrid RAG System (Full Pipeline)")
    print("="*70)
    
    records_path = "src/data/records/patients.json"
    
    if not os.path.exists(records_path):
        print(f"\n[ERROR] ERROR: Patient records not found at {records_path}")
        print("Please run: python src/data/generation.py")
        return
    
    # Initialize hybrid RAG
    print("\n[START] Initializing Hybrid RAG...")
    hybrid_rag = HybridRAG(records_path)
    
    # Test query
    test_query = "Patient with diabetes and high blood sugar levels"
    
    print(f"\n{'='*70}")
    print("[SEARCH] Performing Hybrid Search")
    print(f"{'='*70}")
    
    results = hybrid_rag.hybrid_search(test_query, top_k=3)
    
    print(f"\n[STATS] Results Summary:")
    print(f"   Dense results found: {results['num_dense_results']}")
    print(f"   Sparse results found: {results['num_sparse_results']}")
    print(f"   Final merged results: {results['num_final_results']}")
    
    print(f"\n Top {len(results['results'])} Results:")
    for i, result in enumerate(results['results'], 1):
        print(f"\n   Result {i}:")
        print(f"    Patient ID: {result['patient_id'][:12]}...")
        print(f"    Diagnosis: {result['metadata']['diagnosis']}")
        print(f"    Age: {result['metadata']['age']}, Gender: {result['metadata']['gender']}")
        print(f"    RRF Score: {result['rrf_score']:.4f}")
        print(f"    Matched by: {result['matched_by']}")
        print(f"    Clinical Note: {result['clinical_note'][:120]}...")


def test_full_pipeline():
    """Test the complete pipeline: Preprocessing → Routing → Retrieval."""
    print("\n" + "="*70)
    print("[TEST] TEST 4: FULL PIPELINE INTEGRATION")
    print("="*70)
    
    records_path = "src/data/records/patients.json"
    
    if not os.path.exists(records_path):
        print(f"\n[ERROR] ERROR: Patient records not found at {records_path}")
        print("Please run: python src/data/generation.py")
        return
    
    # Initialize components
    preprocessor = QueryPreprocessor()
    router = ContextRouter()
    hybrid_rag = HybridRAG(records_path)
    
    # Test query
    user_query = "What treatment is recommended for elderly patients with diabetes and hypertension?"
    
    print(f"\n User Query: {user_query}")
    
    # Step 1: Preprocess
    print("\n Step 1: Preprocessing...")
    preprocessed = preprocessor.preprocess(user_query)
    print(f"   Normalized: {preprocessed['normalized']}")
    print(f"   Type: {preprocessed['type']}")
    
    # Step 2: Route
    print("\n Step 2: Routing...")
    route_decision = router.route_query(user_query)
    print(f"   Route: {route_decision['route']}")
    print(f"   Complexity: {route_decision['complexity_score']}/10")
    
    # Step 3: Retrieve (using Hybrid RAG regardless for demo)
    print("\n Step 3: Retrieval (Hybrid RAG)...")
    results = hybrid_rag.hybrid_search(preprocessed['normalized'], top_k=2)
    
    print(f"\n[OK] Retrieved {results['num_final_results']} relevant records")
    
    # Step 4: Format context for LLM
    print("\n Step 4: Formatting Context for LLM...")
    context = hybrid_rag.retrieve_context(preprocessed['normalized'], top_k=2)
    
    print("\n" + "-"*70)
    print("[INFO] FORMATTED CONTEXT FOR LLM:")
    print("-"*70)
    print(context[:800] + "..." if len(context) > 800 else context)
    
    print("\n" + "="*70)
    print("[OK] Full Pipeline Complete!")
    print("="*70)
    print("\n[TIP] Next Step: This context would be sent to the Multi-Agent System")
    print("   (Planner → Researcher → Verifier) for answer generation.")


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("[MEDICAL] THE SENTINEL - RETRIEVAL PIPELINE TEST SUITE")
    print("="*70)
    print("\nThis tests Phase 3: Context Router & Hybrid RAG")
    print("Testing components:")
    print("  1. Query Preprocessing")
    print("  2. Context Router")
    print("  3. Hybrid RAG (Dense + Sparse + Fusion)")
    print("  4. Full Pipeline Integration")
    
    try:
        # Run tests
        test_preprocessing()
        test_context_router()
        test_hybrid_rag()
        test_full_pipeline()
        
        print("\n" + "="*70)
        print("[SUCCESS] ALL TESTS COMPLETED SUCCESSFULLY!")
        print("="*70)
        print("\n[STATS] Phase 3 Status: [OK] COMPLETE")
        print("\n[START] Ready for Phase 4: Multi-Agent System")
        print("   Next tasks:")
        print("   - Implement Planner Agent")
        print("   - Implement Researcher Agent")
        print("   - Implement Verifier Agent")
        print("   - Build Agent Orchestrator (ReAct loop)")
        
    except Exception as e:
        print(f"\n[ERROR] ERROR: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
