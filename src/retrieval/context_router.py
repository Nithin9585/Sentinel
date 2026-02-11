from typing import Literal, Dict
import sys
import os

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.preprocessing import QueryPreprocessor

RouteType = Literal["hybrid_rag", "full_context"]

class ContextRouter:
    """
    Intelligent routing between Hybrid RAG and Full Context processing.
    Step 3 from ARCHITECTURE.md - Context Router (The Brain).
    
    Routing Criteria:
    - Query complexity
    - Query length
    - Need for medical history
    - Temporal information requirements
    """
    
    def __init__(self):
        """Initialize the router with a query preprocessor."""
        self.preprocessor = QueryPreprocessor()
    
    def calculate_query_complexity(self, query: str) -> int:
        """
        Estimate query complexity on a scale of 1-10.
        
        Complexity Indicators:
        - Multiple conditions mentioned
        - Temporal keywords (history, progression, timeline)
        - Comparison requests (vs, compared to, difference)
        - Multi-step reasoning needed
        
        Args:
            query: The user query
            
        Returns:
            Complexity score (1-10)
        """
        query_lower = query.lower()
        complexity_score = 1  # Start with base complexity
        
        # Check for multiple medical conditions (each adds 1 point)
        conditions = [
            'diabetes', 'hypertension', 'heart disease', 'copd', 'asthma',
            'cancer', 'stroke', 'kidney disease', 'liver disease', 'arthritis'
        ]
        conditions_mentioned = sum(1 for cond in conditions if cond in query_lower)
        complexity_score += min(conditions_mentioned, 3)  # Max 3 points
        
        # Check for temporal/historical keywords (adds 2 points)
        temporal_keywords = [
            'history', 'progression', 'timeline', 'over time', 
            'past', 'previously', 'chronic', 'recurrent'
        ]
        if any(keyword in query_lower for keyword in temporal_keywords):
            complexity_score += 2
        
        # Check for comparison requests (adds 2 points)
        comparison_keywords = [
            'vs', 'versus', 'compared to', 'difference between',
            'better than', 'worse than', 'alternative'
        ]
        if any(keyword in query_lower for keyword in comparison_keywords):
            complexity_score += 2
        
        # Check for multi-step reasoning indicators (adds 2 points)
        reasoning_keywords = [
            'why', 'how does', 'explain', 'mechanism', 'cause',
            'relationship', 'correlation', 'impact'
        ]
        if any(keyword in query_lower for keyword in reasoning_keywords):
            complexity_score += 2
        
        # Check query length (long queries = more complex)
        word_count = len(query.split())
        if word_count > 20:
            complexity_score += 1
        
        # Cap at 10
        return min(complexity_score, 10)
    
    def needs_patient_history(self, query: str) -> bool:
        """
        Check if query requires full patient history context.
        
        Args:
            query: The user query
            
        Returns:
            True if patient history is needed
        """
        query_lower = query.lower()
        
        history_indicators = [
            'patient history',
            'medical history',
            'progression',
            'timeline',
            'longitudinal',
            'follow-up',
            'previous',
            'prior',
            'chronic',
            'recurrent',
            'over time',
            'series of',
            'multiple visits'
        ]
        
        return any(indicator in query_lower for indicator in history_indicators)
    
    def has_temporal_info(self, query: str) -> bool:
        """
        Check if query involves temporal/time-based information.
        
        Args:
            query: The user query
            
        Returns:
            True if temporal information is involved
        """
        query_lower = query.lower()
        
        temporal_keywords = [
            'recent', 'current', 'latest', 'today', 'yesterday',
            'last week', 'last month', 'last year',
            'since', 'from', 'until', 'after', 'before',
            'during', 'while', 'when'
        ]
        
        return any(keyword in query_lower for keyword in temporal_keywords)
    
    def route_query(self, query: str) -> Dict:
        """
        Main routing logic to decide between Hybrid RAG or Full Context.
        
        Decision Rules:
        - Complexity > 7 → Full Context
        - Needs patient history → Full Context
        - Has temporal info + Complex → Full Context
        - Otherwise → Hybrid RAG (faster, more focused)
        
        Args:
            query: The user query
            
        Returns:
            Dictionary with route type and reasoning
        """
        # Preprocess query
        preprocessed = self.preprocessor.preprocess(query)
        
        # Calculate factors
        complexity = self.calculate_query_complexity(query)
        needs_history = self.needs_patient_history(query)
        has_temporal = self.has_temporal_info(query)
        query_type = preprocessed['type']
        
        # Routing decision
        route: RouteType
        reasoning = []
        
        # Rule 1: High complexity requires full context for deep reasoning
        if complexity >= 7:
            route = "full_context"
            reasoning.append(f"High complexity ({complexity}/10) requires deep reasoning")
        
        # Rule 2: Patient history explicitly needed
        elif needs_history:
            route = "full_context"
            reasoning.append("Query requires full patient history")
        
        # Rule 3: Temporal + moderate complexity
        elif has_temporal and complexity >= 5:
            route = "full_context"
            reasoning.append("Temporal information with moderate complexity")
        
        # Default: Use Hybrid RAG for faster, focused retrieval
        else:
            route = "hybrid_rag"
            reasoning.append("Factual query suitable for focused retrieval")
        
        return {
            "route": route,
            "query": query,
            "preprocessed_query": preprocessed['normalized'],
            "query_type": query_type,
            "complexity_score": complexity,
            "needs_patient_history": needs_history,
            "has_temporal_info": has_temporal,
            "reasoning": reasoning
        }
    
    def explain_route(self, routing_result: Dict) -> str:
        """
        Generate human-readable explanation of routing decision.
        
        Args:
            routing_result: Output from route_query()
            
        Returns:
            Explanation string
        """
        lines = [
            f" Context Router Decision",
            f"{'='*50}",
            f"Query: {routing_result['query']}",
            f"",
            f"[STATS] Analysis:",
            f"  • Query Type: {routing_result['query_type']}",
            f"  • Complexity: {routing_result['complexity_score']}/10",
            f"  • Needs History: {'Yes' if routing_result['needs_patient_history'] else 'No'}",
            f"  • Temporal Info: {'Yes' if routing_result['has_temporal_info'] else 'No'}",
            f"",
            f" Route Selected: {routing_result['route'].upper()}",
            f"",
            f"[TIP] Reasoning:"
        ]
        
        for reason in routing_result['reasoning']:
            lines.append(f"  • {reason}")
        
        return "\n".join(lines)


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print(" Context Router Test")
    print("=" * 60)
    
    router = ContextRouter()
    
    # Test queries
    test_queries = [
        "What is the treatment for diabetes?",
        "Patient with diabetes AND hypertension - how to manage both?",
        "Explain the patient's medical history and disease progression over time",
        "What caused the recent spike in blood pressure compared to last month?",
        "Drug interaction between metformin and aspirin?",
        "Why does this patient keep having recurrent infections despite treatment?",
        "Best medication for elderly patient with heart disease",
        "Analyze the relationship between the patient's chronic conditions"
    ]
    
    print("\n[TEST] Testing routing decisions:\n")
    
    for i, query in enumerate(test_queries, 1):
        result = router.route_query(query)
        explanation = router.explain_route(result)
        
        print(f"\n{i}. {explanation}")
        print("-" * 60)
