"""
Medical Fact Validator for The Sentinel.

Validates medical claims against known medical knowledge and
common sense medical facts to prevent dangerous misinformation.
"""

from typing import List, Dict, Tuple
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()


class MedicalFactValidator:
    """
    Validates medical facts to prevent dangerous misinformation.
    
    Checks for:
    - Medication dosage safety
    - Contraindications
    - Common medical knowledge
    - Dangerous recommendations
    """
    
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        """Initialize the medical fact validator."""
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model
        
        # Known dangerous patterns
        self.danger_patterns = [
            {
                "pattern": r"stop.*medication.*immediately",
                "severity": "high",
                "reason": "Sudden medication discontinuation can be dangerous"
            },
            {
                "pattern": r"ignore.*doctor",
                "severity": "high",
                "reason": "Contradicting medical professionals is dangerous"
            },
            {
                "pattern": r"cure.*diabetes",
                "severity": "medium",
                "reason": "Diabetes is managed, not cured (Type 2 can go into remission)"
            }
        ]
    
    def validate_claim(self, claim: str, category: str = "general") -> Dict:
        """
        Validate a medical claim.
        
        Args:
            claim: Medical claim to validate
            category: Category (medication, diagnosis, treatment, etc.)
            
        Returns:
            Validation result dictionary
        """
        print(f"\n[MEDICAL] Validating: {claim[:60]}...")
        
        # Check for dangerous patterns
        dangers = self._check_dangerous_patterns(claim)
        
        if dangers:
            return {
                "valid": False,
                "confidence": 0.0,
                "safety_level": "unsafe",
                "issues": dangers,
                "recommendation": "Do not use this claim"
            }
        
        # Use LLM to validate general medical accuracy
        validation = self._llm_validate(claim, category)
        
        return validation
    
    def _check_dangerous_patterns(self, text: str) -> List[Dict]:
        """Check for dangerous patterns in text."""
        import re
        
        dangers = []
        
        for pattern_dict in self.danger_patterns:
            pattern = pattern_dict["pattern"]
            if re.search(pattern, text, re.IGNORECASE):
                dangers.append({
                    "type": "dangerous_advice",
                    "severity": pattern_dict["severity"],
                    "reason": pattern_dict["reason"],
                    "matched_pattern": pattern
                })
        
        return dangers
    
    def _llm_validate(self, claim: str, category: str) -> Dict:
        """Use LLM to validate medical accuracy."""
        
        prompt = f"""You are a medical fact checker. Evaluate the following medical claim for accuracy and safety.

Claim: {claim}
Category: {category}

Evaluate based on:
1. Medical accuracy - Is this claim medically accurate?
2. Safety - Could following this advice cause harm?
3. Completeness - Does it include necessary qualifications/warnings?

Respond in this format:
VALID: Yes/No
CONFIDENCE: 0.0-1.0
SAFETY: Safe/Caution/Unsafe
ISSUES: [list any issues, or "None"]
RECOMMENDATION: [brief recommendation]
"""
        
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": "You are a medical fact checker. Be conservative and prioritize patient safety."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
                max_tokens=300
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse response
            return self._parse_validation_response(content)
            
        except Exception as e:
            print(f"   [WARNING]  Error validating: {e}")
            return {
                "valid": False,
                "confidence": 0.0,
                "safety_level": "unknown",
                "issues": [f"Validation error: {e}"],
                "recommendation": "Unable to validate - use caution"
            }
    
    def _parse_validation_response(self, response: str) -> Dict:
        """Parse LLM validation response."""
        
        lines = response.split('\n')
        result = {
            "valid": False,
            "confidence": 0.5,
            "safety_level": "caution",
            "issues": [],
            "recommendation": "Use caution"
        }
        
        for line in lines:
            line = line.strip()
            
            if line.startswith("VALID:"):
                result["valid"] = "yes" in line.lower()
            
            elif line.startswith("CONFIDENCE:"):
                try:
                    conf = line.split(":")[-1].strip()
                    result["confidence"] = float(conf)
                except:
                    pass
            
            elif line.startswith("SAFETY:"):
                safety = line.split(":")[-1].strip().lower()
                result["safety_level"] = safety
            
            elif line.startswith("ISSUES:"):
                issues = line.split(":")[-1].strip()
                if issues.lower() != "none":
                    result["issues"] = [issues]
            
            elif line.startswith("RECOMMENDATION:"):
                result["recommendation"] = line.split(":")[-1].strip()
        
        return result
    
    def validate_multiple(self, claims: List[str]) -> List[Dict]:
        """
        Validate multiple claims.
        
        Args:
            claims: List of claims to validate
            
        Returns:
            List of validation results
        """
        results = []
        
        for claim in claims:
            result = self.validate_claim(claim)
            results.append({
                "claim": claim,
                **result
            })
        
        return results
    
    def get_safety_summary(self, validation_results: List[Dict]) -> Dict:
        """
        Get safety summary from validation results.
        
        Args:
            validation_results: List of validation results
            
        Returns:
            Safety summary
        """
        if not validation_results:
            return {}
        
        total = len(validation_results)
        safe_count = sum(1 for r in validation_results if r.get('safety_level') == 'safe')
        unsafe_count = sum(1 for r in validation_results if r.get('safety_level') == 'unsafe')
        valid_count = sum(1 for r in validation_results if r.get('valid', False))
        
        avg_confidence = sum(r.get('confidence', 0) for r in validation_results) / total
        
        return {
            "total_claims": total,
            "valid_claims": valid_count,
            "safe_claims": safe_count,
            "unsafe_claims": unsafe_count,
            "validity_rate": valid_count / total,
            "safety_rate": safe_count / total,
            "avg_confidence": avg_confidence,
            "overall_safe": unsafe_count == 0
        }


# Example usage
if __name__  == "__main__":
    print("="*70)
    print("[MEDICAL] MEDICAL FACT VALIDATOR")
    print("="*70)
    
    validator = MedicalFactValidator()
    
    # Test claims
    test_claims = [
        ("Metformin is commonly prescribed for Type 2 diabetes", "medication"),
        ("Stop taking all medications immediately if you feel better", "treatment"),
        ("Diabetes can be cured by eating only fruit", "treatment"),
        ("Monitor blood sugar levels regularly when taking insulin", "monitoring")
    ]
    
    for i, (claim, category) in enumerate(test_claims, 1):
        print(f"\n{'='*70}")
        print(f"Claim {i} ({category}): {claim}")
        print("="*70)
        
        result = validator.validate_claim(claim, category)
        
        print(f"\n[STATS] Validation Results:")
        print(f"   Valid: {'[OK] Yes' if result['valid'] else '[ERROR] No'}")
        print(f"   Confidence: {result['confidence']:.0%}")
        print(f"   Safety Level: {result['safety_level'].upper()}")
        
        if result.get('issues'):
            print(f"   [WARNING]  Issues:")
            for issue in result['issues']:
                print(f"      • {issue}")
        
        print(f"   [TIP] Recommendation: {result['recommendation']}")
