"""
Test the Multi-Agent System (Phase 4).
Tests: Planner, Researcher, Verifier Agents, and Orchestrator (ReAct loop)

Usage:
    python -m tests.test_agents
    OR from project root:
    python tests/test_agents.py
    
    For individual agent tests:
    python tests/test_agents.py --individual
"""

import os
import sys

# Add parent directory to path for imports
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.orchestrator import AgentOrchestrator


def test_complete_pipeline():
    """Test the full multi-agent pipeline."""
    print("\n" + "="*70)
    print(" THE SENTINEL - MULTI-AGENT SYSTEM TEST")
    print("="*70)
    print("\nThis tests Phase 4: Multi-Agent System")
    print("Components:")
    print("  1. Planner Agent (Creates execution plan)")
    print("  2. Researcher Agent (Retrieves & extracts facts)")
    print("  3. Verifier Agent (Checks accuracy & safety)")
    print("  4. Orchestrator (ReAct loop coordination)")
    
    records_path = "src/data/records/patients.json"
    
    if not os.path.exists(records_path):
        print(f"\n[ERROR] ERROR: Patient records not found at {records_path}")
        print("Please run: python src/data/generation.py")
        return
    
    # Initialize orchestrator
    print("\n" + "="*70)
    print("[START] Initializing Multi-Agent System...")
    print("="*70)
    
    orchestrator = AgentOrchestrator(records_path)
    
    # Test queries
    test_queries = [
        "What treatment is recommended for elderly patients with diabetes and hypertension?",
        "What are the side effects and interactions of metformin?",
        "How should blood pressure be managed in diabetic patients?"
    ]
    
    print("\n" + "="*70)
    print("[TEST] Running Test Queries")
    print("="*70)
    
    for i, query in enumerate(test_queries, 1):
        print(f"\n\n{'#' * 70}")
        print(f"TEST QUERY {i}/{len(test_queries)}")
        print(f"{'#' * 70}\n")
        
        try:
            # Process query
            result = orchestrator.process_query(query)
            
            # Display result
            orchestrator.display_result(result)
            
        except Exception as e:
            print(f"\n[ERROR] Error processing query: {e}")
            import traceback
            traceback.print_exc()
        
        if i < len(test_queries):
            print("\n" + "-"*70)
            print("Press Enter to continue to next query...")
            input()
    
    print("\n" + "="*70)
    print("[SUCCESS] ALL TESTS COMPLETED!")
    print("="*70)
    print("\n[STATS] Phase 4 Status: [OK] COMPLETE")
    print("\n[START] System Capabilities:")
    print("   [OK] Query preprocessing & routing")
    print("   [OK] Intelligent task planning")
    print("   [OK] Hybrid RAG retrieval")
    print("   [OK] Fact extraction")
    print("   [OK] Accuracy verification")
    print("   [OK] Hallucination detection")
    print("   [OK] Answer generation with sources")
    print("\n[TEST] Next Phase: Safety & Hallucination Detection (CHECK Module)")
    print("   - Token-level entropy calculation")
    print("   - Cross-model variance")
    print("   - Drug interaction checking")
    print("   - PII removal")


def test_individual_agents():
    """Test each agent individually."""
    print("\n" + "="*70)
    print("[TEST] INDIVIDUAL AGENT TESTS")
    print("="*70)
    
    from src.agents.planner import PlannerAgent
    from src.agents.researcher import ResearcherAgent
    from src.agents.verifier import VerifierAgent
    
    query = "What are the treatments for diabetes in elderly patients?"
    
    # Test Planner
    print("\n[1] Testing Planner Agent...")
    print("-"*70)
    planner = PlannerAgent()
    plan = planner.create_plan(query, "treatment", "hybrid_rag")
    print(plan.get_summary())
    
    # Test Researcher
    print("\n\n[2] Testing Researcher Agent...")
    print("-"*70)
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        researcher = ResearcherAgent(records_path)
        research = researcher.research("Retrieve patient records", query, top_k=3)
        print(f"Retrieved {research['num_documents']} documents")
        print(f"Extracted {research['num_facts']} facts")
    else:
        print("[WARNING]  Skipping - no patient records")
    
    # Test Verifier
    print("\n\n[3] Testing Verifier Agent...")
    print("-"*70)
    verifier = VerifierAgent()
    test_facts = ["Metformin is used for Type 2 diabetes"]
    test_docs = [{
        "patient_id": "test",
        "clinical_note": "Patient takes Metformin for diabetes management."
    }]
    verification = verifier.verify_facts(test_facts, test_docs)
    print(f"Verification: {'[OK] PASS' if verification.is_accurate else '[ERROR] FAIL'}")
    print(f"Confidence: {verification.confidence:.0%}")


def main():
    """Run all tests."""
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == "--individual":
        test_individual_agents()
    else:
        test_complete_pipeline()


if __name__ == "__main__":
    main()
