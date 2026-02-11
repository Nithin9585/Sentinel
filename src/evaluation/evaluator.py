"""
Evaluation runner for The Sentinel system.

Runs benchmark queries through the system and generates evaluation reports.

Usage:
    python -m evaluation.evaluator
    OR from project root:
    python src/evaluation/evaluator.py
"""

import sys
import os
from typing import List, Dict
import json
from datetime import datetime

# Add parent directories to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'src'))

from src.agents.orchestrator import SentinelGraph
from src.evaluation.metrics import (
    AnswerQualityMetrics,
    RetrievalMetrics,
    HallucinationMetrics,
    SystemMetrics,
    EvaluationResult
)
from src.evaluation.benchmark import BENCHMARK_QUERIES, get_benchmark_stats


class SystemEvaluator:
    """Evaluates the complete multi-agent system."""
    
    def __init__(self, records_path: str = "src/data/records/patients.json"):
        """Initialize the evaluator."""
        self.orchestrator = SentinelGraph(records_path)
        self.results: List[EvaluationResult] = []
    
    def evaluate_single_query(self, query: str, expected_topics: List[str] = None) -> EvaluationResult:
        """
        Evaluate a single query through the system.
        
        Args:
            query: The query to evaluate
            expected_topics: Expected topics for completeness check
            
        Returns:
            EvaluationResult
        """
        print(f"\n[NOTE] Evaluating: {query[:60]}...")
        
        # Run through system
        result = self.orchestrator.process_query(query)
        
        # Extract metrics
        answer = result.get('answer', '')
        confidence = result.get('confidence', 0.0)
        verified = result.get('verified', False)
        
        verification_results = result.get('verification_results', {})
        metadata = result.get('metadata', {})
        
        # Create evaluation result
        eval_result = EvaluationResult(
            query=query,
            answer_generated=bool(answer),
            answer_length=len(answer) if answer else 0,
            num_documents_retrieved=metadata.get('num_documents_retrieved', 0),
            num_facts_extracted=metadata.get('num_facts_extracted', 0),
            verification_passed=verified,
            confidence_score=confidence,
            num_supported_facts=len(verification_results.get('supported_claims', [])),
            num_unsupported_facts=len(verification_results.get('unsupported_claims', [])),
            hallucination_detected=result.get('hallucination_detected', False),
            safety_issues=result.get('safety_issues', []),
            quality_score=metadata.get('quality_score', 0.0),
            audit_feedback=metadata.get('audit_feedback', {})
        )
        
        # Calculate additional quality metrics if expected topics provided
        if expected_topics and answer:
            completeness = AnswerQualityMetrics.calculate_completeness(answer, expected_topics)
            relevance = AnswerQualityMetrics.calculate_relevance(answer, query)
            
            print(f"   [OK] Answer generated ({len(answer)} chars)")
            print(f"   [STATS] Confidence: {confidence:.0%}")
            print(f"   [NOTE] Completeness: {completeness:.0%}")
            print(f"   [TEST] Relevance: {relevance:.0%}")
        else:
            print(f"   [OK] Answer generated: {bool(answer)}")
            print(f"   [STATS] Confidence: {confidence:.0%}")
        
        return eval_result
    
    def run_benchmark(self, categories: List[str] = None, max_queries: int = None) -> List[EvaluationResult]:
        """
        Run the full benchmark evaluation.
        
        Args:
            categories: List of categories to test (None = all)
            max_queries: Maximum number of queries to test (None = all)
            
        Returns:
            List of evaluation results
        """
        print("\n" + "="*70)
        print("[STATS] RUNNING BENCHMARK EVALUATION")
        print("="*70)
        
        # Filter queries
        queries = BENCHMARK_QUERIES
        if categories:
            queries = [q for q in queries if q.category in categories]
        if max_queries:
            queries = queries[:max_queries]
        
        print(f"\nEvaluating {len(queries)} queries...")
        
        self.results = []
        
        for i, benchmark_query in enumerate(queries, 1):
            print(f"\n{'='*70}")
            print(f"Query {i}/{len(queries)}")
            print(f"{'='*70}")
            print(f"Category: {benchmark_query.category}")
            print(f"Difficulty: {benchmark_query.difficulty}")
            
            try:
                result = self.evaluate_single_query(
                    query=benchmark_query.query,
                    expected_topics=benchmark_query.expected_topics
                )
                self.results.append(result)
                
            except Exception as e:
                print(f"[ERROR] Error evaluating query: {e}")
                # Create failed result
                failed_result = EvaluationResult(
                    query=benchmark_query.query,
                    answer_generated=False,
                    answer_length=0,
                    num_documents_retrieved=0,
                    num_facts_extracted=0,
                    verification_passed=False,
                    confidence_score=0.0,
                    num_supported_facts=0,
                    num_unsupported_facts=0,
                    hallucination_detected=False,
                    safety_issues=[str(e)]
                )
                self.results.append(failed_result)
        
        return self.results
    
    def generate_report(self) -> Dict:
        """
        Generate a comprehensive evaluation report.
        
        Returns:
            Dictionary containing the full report
        """
        if not self.results:
            return {"error": "No results to report"}
        
        # Calculate aggregate metrics
        aggregate_metrics = SystemMetrics.calculate_aggregate_scores(self.results)
        
        # Generate report
        report = {
            "timestamp": datetime.now().isoformat(),
            "total_queries": len(self.results),
            "aggregate_metrics": aggregate_metrics,
            "individual_results": [
                {
                    "query": r.query[:80],
                    "answer_generated": r.answer_generated,
                    "confidence": r.confidence_score,
                    "verified": r.verification_passed,
                    "hallucination": r.hallucination_detected,
                    "docs_retrieved": r.num_documents_retrieved,
                    "facts_extracted": r.num_facts_extracted
                }
                for r in self.results
            ]
        }
        
        return report
    
    def print_report(self):
        """Print a formatted evaluation report."""
        if not self.results:
            print("\n[WARNING]  No results to report")
            return
        
        report = self.generate_report()
        metrics = report['aggregate_metrics']
        
        print("\n" + "="*70)
        print("[STATS] EVALUATION REPORT")
        print("="*70)
        
        print(f"\n[INFO] Overview:")
        print(f"   Total Queries: {report['total_queries']}")
        print(f"   Timestamp: {report['timestamp']}")
        
        print(f"\n[OK] Success Rates:")
        print(f"   Answer Generation: {metrics['answer_success_rate']:.1%}")
        print(f"   Verification Pass: {metrics['verification_pass_rate']:.1%}")
        
        print(f"\n[RESULTS] Average Metrics:")
        print(f"   Confidence Score: {metrics['avg_confidence']:.2f} ({metrics['avg_confidence']*100:.0f}%)")
        print(f"   Documents Retrieved: {metrics['avg_documents_retrieved']:.1f}")
        print(f"   Facts Extracted: {metrics['avg_facts_extracted']:.1f}")
        print(f"   Answer Length: {metrics['avg_answer_length']:.0f} chars")
        
        print(f"\n  Verification:")
        print(f"   Avg Supported Facts: {metrics['avg_supported_facts']:.1f}")
        print(f"   Avg Unsupported Facts: {metrics['avg_unsupported_facts']:.1f}")
        
        print(f"\n[TEST] Confidence Distribution:")
        print(f"   High (≥80%): {metrics['high_confidence_rate']:.1%}")
        print(f"   Medium (60-80%): {metrics['medium_confidence_rate']:.1%}")
        print(f"   Low (<60%): {metrics['low_confidence_rate']:.1%}")
        
        print(f"\n[WARNING]  Issues:")
        print(f"   Hallucination Detection Rate: {metrics['hallucination_detection_rate']:.1%}")
        print(f"   Queries with Safety Issues: {metrics['queries_with_safety_issues']:.1%}")
        
        # Performance grade
        avg_conf = metrics['avg_confidence']
        success_rate = metrics['answer_success_rate']
        
        if avg_conf >= 0.8 and success_rate >= 0.9:
            grade = "A - Excellent"
        elif avg_conf >= 0.7 and success_rate >= 0.8:
            grade = "B - Good"
        elif avg_conf >= 0.6 and success_rate >= 0.7:
            grade = "C - Satisfactory"
        else:
            grade = "D - Needs Improvement"
        
        print(f"\n Overall Grade: {grade}")
        
        print("\n" + "="*70)
    
    def save_report(self, filename: str = "evaluation_report.json"):
        """Save the evaluation report to a JSON file."""
        report = self.generate_report()
        
        output_path = os.path.join("src", "evaluation", "results", filename)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n Report saved to: {output_path}")


def main():
    """Run evaluation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Evaluate The Sentinel system")
    parser.add_argument("--quick", action="store_true", help="Run quick test (5 queries)")
    parser.add_argument("--category", type=str, help="Test specific category")
    parser.add_argument("--save", action="store_true", help="Save report to file")
    
    args = parser.parse_args()
    
    records_path = "src/data/records/patients.json"
    
    if not os.path.exists(records_path):
        print(f"\n[ERROR] ERROR: Patient records not found at {records_path}")
        print("Please run: python src/data/generation.py")
        return
    
    # Show benchmark stats
    stats = get_benchmark_stats()
    print("\n" + "="*70)
    print("[INFO] BENCHMARK DATASET")
    print("="*70)
    print(f"\nTotal Queries: {stats['total_queries']}")
    print(f"\nCategories: {', '.join(stats['categories'].keys())}")
    print(f"Difficulties: {', '.join(stats['difficulties'].keys())}")
    
    # Initialize evaluator
    print("\n[START] Initializing evaluator...")
    evaluator = SystemEvaluator(records_path)
    
    # Run evaluation
    max_queries = 5 if args.quick else None
    categories = [args.category] if args.category else None
    
    evaluator.run_benchmark(categories=categories, max_queries=max_queries)
    
    # Print report
    evaluator.print_report()
    
    # Save if requested
    if args.save:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        evaluator.save_report(f"evaluation_{timestamp}.json")


if __name__ == "__main__":
    main()
