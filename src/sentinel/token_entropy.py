"""
Token Entropy Calculator for The Sentinel.

Measures uncertainty in LLM outputs by calculating token-level entropy.
Higher entropy = more uncertainty = potential hallucination.

Based on research showing that hallucinated content often has
higher token entropy than factual content.
"""

import math
from typing import Dict, List, Tuple
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()


class TokenEntropyCalculator:
    """
    Calculates token-level entropy to detect uncertainty in LLM outputs.
    
    Higher entropy scores indicate less certainty, which correlates with
    potential hallucinations or unreliable information.
    """
    
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize the entropy calculator.
        
        Args:
            model: LLM model to use
        """
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model
    
    def calculate_entropy(self, text: str, context: str = "") -> Dict:
        """
        Calculate entropy for generated text.
        
        Args:
            text: Text to analyze
            context: Optional context that was used to generate the text
            
        Returns:
            Dictionary with entropy metrics
        """
        # Note: Groq API doesn't expose logprobs directly like OpenAI,
        # so we use a proxy method: regenerate with temperature variations
        # and measure consistency
        
        if not text or len(text.strip()) == 0:
            return {
                "avg_entropy": 0.0,
                "max_entropy": 0.0,
                "high_entropy_ratio": 0.0,
                "confidence": 1.0,
                "reliable": True
            }
        
        # Generate multiple variations to measure consistency
        variations = self._generate_variations(text, context, num_variations=3)
        
        # Calculate consistency score
        consistency = self._calculate_consistency(text, variations)
        
        # Estimate entropy from consistency
        # Low consistency = high entropy = low confidence
        avg_entropy = 1.0 - consistency
        
        # Classify reliability
        confidence = consistency
        reliable = confidence >= 0.7  # 70% threshold
        
        return {
            "avg_entropy": avg_entropy,
            "max_entropy": avg_entropy * 1.2,  # Approximate max
            "high_entropy_ratio": avg_entropy,
            "confidence": confidence,
            "reliable": reliable,
            "variations_checked": len(variations)
        }
    
    def _generate_variations(self, text: str, context: str, num_variations: int = 3) -> List[str]:
        """
        Generate variations of the text to measure consistency.
        
        Args:
            text: Original text
            context: Context for generation
            num_variations: Number of variations to generate
            
        Returns:
            List of text variations
        """
        variations = []
        
        prompt = f"""Rephrase the following medical statement while preserving all factual content:

Original: {text}

Rephrased version (keep all medical facts identical):"""
        
        if context:
            prompt = f"Context: {context}\n\n{prompt}"
        
        for i in range(num_variations):
            try:
                response = self.client.chat.completions.create(
                    model=self.model,
                    messages=[
                        {"role": "system", "content": "You are a medical fact checker. Rephrase statements while preserving all facts."},
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0.3,  # Low temp for consistency
                    max_tokens=500
                )
                
                variation = response.choices[0].message.content.strip()
                variations.append(variation)
                
            except Exception as e:
                print(f"[WARNING]  Error generating variation {i+1}: {e}")
        
        return variations
    
    def _calculate_consistency(self, original: str, variations: List[str]) -> float:
        """
        Calculate how consistent the variations are with the original.
        
        Uses simple word overlap as a proxy for semantic consistency.
        
        Args:
            original: Original text
            variations: List of variations
            
        Returns:
            Consistency score (0-1)
        """
        if not variations:
            return 0.5  # Unknown
        
        # Extract key medical terms
        original_terms = self._extract_medical_terms(original)
        
        if not original_terms:
            return 0.5
        
        # Check how many variations preserve these terms
        preservation_scores = []
        
        for variation in variations:
            variation_terms = self._extract_medical_terms(variation)
            
            if not variation_terms:
                preservation_scores.append(0.0)
                continue
            
            # Calculate overlap
            overlap = len(original_terms & variation_terms)
            score = overlap / len(original_terms)
            preservation_scores.append(score)
        
        # Average preservation = consistency
        return sum(preservation_scores) / len(preservation_scores) if preservation_scores else 0.5
    
    def _extract_medical_terms(self, text: str) -> set:
        """
        Extract medical terms from text (simple approach).
        
        Args:
            text: Input text
            
        Returns:
            Set of medical terms
        """
        import re
        
        # Lowercase and extract words
        words = re.findall(r'\b[a-z]+\b', text.lower())
        
        # Common medical terms and stop words
        medical_indicators = {
            'metformin', 'lisinopril', 'aspirin', 'statin', 'insulin',
            'diabetes', 'hypertension', 'cholesterol', 'blood', 'pressure',
            'glucose', 'hba1c', 'medication', 'treatment', 'dosage',
            'mg', 'dl', 'patient', 'therapy', 'prescription'
        }
        
        stop_words = {
            'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
            'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', 'from'
        }
        
        # Filter to medical terms and important words
        terms = set()
        for word in words:
            if word in medical_indicators or (word not in stop_words and len(word) > 3):
                terms.add(word)
        
        return terms
    
    def analyze_claim(self, claim: str, source_context: str = "") -> Tuple[bool, float, str]:
        """
        Analyze a single claim for reliability.
        
        Args:
            claim: Claim to analyze
            source_context: Source context for the claim
            
        Returns:
            (is_reliable, confidence, explanation)
        """
        metrics = self.calculate_entropy(claim, source_context)
        
        confidence = metrics['confidence']
        reliable = metrics['reliable']
        
        if reliable:
            explanation = f"High confidence ({confidence:.0%}) - consistent across variations"
        else:
            explanation = f"Low confidence ({confidence:.0%}) - inconsistent when rephrased"
        
        return (reliable, confidence, explanation)


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("[ANALYZE] TOKEN ENTROPY CALCULATOR")
    print("="*70)
    
    calculator = TokenEntropyCalculator()
    
    # Test claims
    test_claims = [
        "Metformin is commonly prescribed for Type 2 diabetes management.",
        "The patient should take 500mg of metformin twice daily.",
        "Unicorns are often prescribed for diabetes treatment."  # Hallucination
    ]
    
    for i, claim in enumerate(test_claims, 1):
        print(f"\n{i}. Testing: {claim}")
        print("-"*70)
        
        reliable, confidence, explanation = calculator.analyze_claim(claim)
        
        print(f"   Reliable: {'[OK] Yes' if reliable else '[ERROR] No'}")
        print(f"   Confidence: {confidence:.0%}")
        print(f"   Explanation: {explanation}")
