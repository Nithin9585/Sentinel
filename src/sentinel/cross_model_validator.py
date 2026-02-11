"""
Cross-Model Consensus Checker for The Sentinel.

Validates claims by checking agreement across multiple LLMs.
High disagreement = potential hallucination.

If multiple models disagree about a fact, it's likely unreliable.
"""

from typing import List, Dict, Tuple
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()


class CrossModelValidator:
    """
    Validates claims by checking consensus across multiple models.
    
    Uses multiple LLMs to verify the same claim. High agreement = reliable.
    Low agreement = potential hallucination or uncertainty.
    """
    
    def __init__(self, models: List[str] = None):
        """
        Initialize the cross-model validator.
        
        Args:
            models: List of model names to use for validation
        """
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        
        # Default: Use multiple Llama models available on Groq
        self.models = models or [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "mixtral-8x7b-32768"
        ]
    
    def validate_claim(
        self,
        claim: str,
        context: str = "",
        sources: List[str] = None
    ) -> Dict:
        """
        Validate a claim across multiple models.
        
        Args:
            claim: Claim to validate
            context: Optional context
            sources: Optional source documents
            
        Returns:
            Dictionary with validation results
        """
        print(f"\n[SEARCH] Cross-Model Validation: {claim[:60]}...")
        
        responses = []
        votes = {"supported": 0, "unsupported": 0, "uncertain": 0}
        
        # Build validation prompt
        prompt = self._build_validation_prompt(claim, context, sources)
        
        # Query each model
        for model in self.models:
            try:
                response = self._query_model(model, prompt)
                responses.append({
                    "model": model,
                    "response": response,
                    "verdict": self._parse_verdict(response)
                })
                
                # Count votes
                verdict = self._parse_verdict(response)
                votes[verdict] += 1
                
                print(f"   {model}: {verdict.upper()}")
                
            except Exception as e:
                print(f"   [WARNING]  {model}: Error - {e}")
        
        # Calculate consensus
        total_votes = sum(votes.values())
        if total_votes == 0:
            return {
                "consensus": "uncertain",
                "confidence": 0.0,
                "agreement_rate": 0.0,
                "votes": votes,
                "reliable": False
            }
        
        # Determine consensus
        max_votes = max(votes.values())
        consensus = max(votes, key=votes.get)
        agreement_rate = max_votes / total_votes
        
        # Confidence based on agreement
        confidence = agreement_rate
        reliable = consensus == "supported" and agreement_rate >= 0.67  # 2/3 majority
        
        return {
            "consensus": consensus,
            "confidence": confidence,
            "agreement_rate": agreement_rate,
            "votes": votes,
            "responses": responses,
            "reliable": reliable
        }
    
    def _build_validation_prompt(
        self,
        claim: str,
        context: str = "",
        sources: List[str] = None
    ) -> str:
        """Build the validation prompt."""
        
        prompt = f"""You are a medical fact checker. Evaluate if the following claim is SUPPORTED by the provided sources.

Claim: {claim}

"""
        
        if sources:
            prompt += "Sources:\n"
            for i, source in enumerate(sources[:3], 1):  # Limit to 3 sources
                prompt += f"{i}. {source[:200]}...\n"
            prompt += "\n"
        
        if context:
            prompt += f"Context: {context}\n\n"
        
        prompt += """Based on the sources, is this claim:
- SUPPORTED: The claim is directly supported by the sources
- UNSUPPORTED: The claim contradicts the sources or adds information not in sources  
- UNCERTAIN: The sources don't provide enough information

Respond with ONLY ONE WORD: SUPPORTED, UNSUPPORTED, or UNCERTAIN"""
        
        return prompt
    
    def _query_model(self, model: str, prompt: str) -> str:
        """Query a single model."""
        
        response = self.client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a precise medical fact checker. Answer with only: SUPPORTED, UNSUPPORTED, or UNCERTAIN."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1,  # Low temperature for consistency
            max_tokens=10  # Very short response
        )
        
        return response.choices[0].message.content.strip()
    
    def _parse_verdict(self, response: str) -> str:
        """Parse the model's verdict."""
        
        response_lower = response.lower()
        
        if "supported" in response_lower and "unsupported" not in response_lower:
            return "supported"
        elif "unsupported" in response_lower:
            return "unsupported"
        else:
            return "uncertain"
    
    def validate_multiple_claims(
        self,
        claims: List[str],
        sources: List[str] = None
    ) -> List[Dict]:
        """
        Validate multiple claims.
        
        Args:
            claims: List of claims to validate
            sources: Optional source documents
            
        Returns:
            List of validation results
        """
        results = []
        
        for claim in claims:
            result = self.validate_claim(claim, sources=sources)
            results.append({
                "claim": claim,
                **result
            })
        
        return results
    
    def get_summary(self, validation_results: List[Dict]) -> Dict:
        """
        Get summary statistics from validation results.
        
        Args:
            validation_results: List of validation results
            
        Returns:
            Summary dictionary
        """
        if not validation_results:
            return {}
        
        total = len(validation_results)
        reliable_count = sum(1 for r in validation_results if r.get('reliable', False))
        avg_confidence = sum(r.get('confidence', 0) for r in validation_results) / total
        avg_agreement = sum(r.get('agreement_rate', 0) for r in validation_results) / total
        
        consensus_counts = {}
        for r in validation_results:
            consensus = r.get('consensus', 'uncertain')
            consensus_counts[consensus] = consensus_counts.get(consensus, 0) + 1
        
        return {
            "total_claims": total,
            "reliable_claims": reliable_count,
            "reliability_rate": reliable_count / total,
            "avg_confidence": avg_confidence,
            "avg_agreement_rate": avg_agreement,
            "consensus_distribution": consensus_counts
        }


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("[CONSENSUS] CROSS-MODEL CONSENSUS CHECKER")
    print("="*70)
    
    validator = CrossModelValidator()
    
    # Test claims
    test_cases = [
        {
            "claim": "Metformin is a first-line medication for Type 2 diabetes",
            "sources": [
                "Patient is taking Metformin 500mg twice daily for diabetes management.",
                "Metformin is commonly prescribed for Type 2 diabetes patients."
            ]
        },
        {
            "claim": "Aspirin causes severe liver damage in all patients",
            "sources": [
                "Patient is taking Aspirin 81mg daily for cardiovascular protection.",
                "Aspirin is well-tolerated by this patient with no adverse effects."
            ]
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"Test {i}: {test['claim']}")
        print("="*70)
        
        result = validator.validate_claim(
            claim=test['claim'],
            sources=test['sources']
        )
        
        print(f"\n[STATS] Results:")
        print(f"   Consensus: {result['consensus'].upper()}")
        print(f"   Agreement Rate: {result['agreement_rate']:.0%}")
        print(f"   Confidence: {result['confidence']:.0%}")
        print(f"   Reliable: {'[OK] Yes' if result['reliable'] else '[ERROR] No'}")
        print(f"   Votes: {result['votes']}")
