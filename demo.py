"""
Demo script for The Sentinel Multi-Agent System.

This demonstrates the complete pipeline with a live medical query.

Usage:
    python demo.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from agents.orchestrator import SentinelGraph


def main():
    """Run a demo query through the multi-agent system."""
    
    print("\n" + "="*70)
    print("[MEDICAL] THE SENTINEL - LANGGRAPH MULTI-AGENT AI")
    print("="*70)
    
    records_path = "src/data/records/patients.json"
    
    if not os.path.exists(records_path):
        print(f"\n[ERROR] ERROR: Patient records not found at {records_path}")
        print("Please run: python src/data/generation.py")
        return
    
    # Initialize the LangGraph system
    print("\n Initializing LangGraph Multi-Agent System...")
    sentinel = SentinelGraph(records_path)
    
    # Demo queries
    demo_queries = [
        "What treatment is recommended for elderly patients with diabetes and hypertension?",
        "What are the side effects of metformin?",
        "How should blood pressure be managed in diabetic patients?",
    ]
    
    print("\n" + "="*70)
    print("[INFO] Available Demo Queries:")
    print("="*70)
    for i, query in enumerate(demo_queries, 1):
        print(f"{i}. {query}")
    
    print("\nOr enter your own query below.")
    print("-"*70)
    
    # Get user input
    choice = input("\nSelect a query (1-3) or press Enter to use custom query: ").strip()
    
    if choice in ['1', '2', '3']:
        query = demo_queries[int(choice) - 1]
    else:
        query = input("Enter your medical query: ").strip()
        if not query:
            query = demo_queries[0]  # Default
            print(f"Using default query: {query}")
    
    print("\n" + "="*70)
    print("[START] Processing Query Through Multi-Agent Pipeline")
    print("="*70)
    
    # Process the query
    result = sentinel.process_query(query)
    
    # Display the result
    sentinel.display_result(result)
    
    # Additional insights
    print("\n" + "="*70)
    print("[STATS] DETAILED INSIGHTS")
    print("="*70)
    
    print(f"\n[SEARCH] Retrieved Context:")
    for i, source in enumerate(result['sources'][:3], 1):
        print(f"\n   Source {i}:")
        print(f"   Patient ID: {source['patient_id'][:12]}...")
        print(f"   Evidence: {source['claim']}")
        if 'clinical_note_snippet' in source:
            print(f"   Snippet: {source['clinical_note_snippet'][:100]}...")
    
    if result['hallucination_detected']:
        print(f"\n[WARNING]  Hallucination Warning:")
        print(f"   The system detected potential inaccuracies in the generated answer.")
    
    if result['safety_issues']:
        print(f"\n Safety Concerns:")
        for issue in result['safety_issues']:
            print(f"   • {issue}")
    
    print(f"\n[OK] Confidence Level: {result['confidence']:.0%}")
    print(f"   {'High confidence' if result['confidence'] >= 0.8 else 'Medium confidence' if result['confidence'] >= 0.6 else 'Low confidence'}")
    
    print("\n" + "="*70)
    print("Demo Complete!")
    print("="*70)
    
    # Ask if user wants to try another query
    print("\nWant to try another query? Run: python demo.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user.")
    except Exception as e:
        print(f"\n[ERROR] Error: {e}")
        import traceback
        traceback.print_exc()
