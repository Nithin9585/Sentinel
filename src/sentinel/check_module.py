"""
CHECK Module - Comprehensive Safety & Hallucination Detection.

Integrates all safety components:
- Token Entropy Analysis
- Cross-Model Validation
- Medical Fact Validation
- PII Detection & Removal

This is the main safety layer that wraps the multi-agent system.
"""

from typing import Dict, List
from .token_entropy import TokenEntropyCalculator
from .cross_model_validator import CrossModelValidator
from .medical_validator import MedicalFactValidator
from .pii_detector import PIIDetector


class CHECKModule:
    """
    Comprehensive Health & Evidence Consistency Keeper.
    
    Main safety module that performs multi-layered validation:
    1. Entropy analysis - Detect uncertainty
    2. Cross-model consensus - Verify with multiple models
    3. Medical fact validation - Check medical accuracy
    4. PII removal - Ensure HIPAA compliance
    """
    
    def __init__(self, enable_all: bool = True):
        """
        Initialize the CHECK module.
        
        Args:
            enable_all: If True, enable all validators (slower but safer)
        """
        print("\n[SAFETY]  Initializing CHECK Module...")
        
        self.entropy_calculator = TokenEntropyCalculator() if enable_all else None
        self.cross_model_validator = CrossModelValidator() if enable_all else None
        self.medical_validator = MedicalFactValidator()  # Always on
        self.pii_detector = PIIDetector()  # Always on
        
        self.enable_all = enable_all
        
        print("   [OK] Medical Validator: Active")
        print("   [OK] PII Detector: Active")
        
        if enable_all:
            print("   [OK] Entropy Calculator: Active")
            print("   [OK] Cross-Model Validator: Active")
        else:
            print("   [WARNING]  Entropy Calculator: Disabled (fast mode)")
            print("   [WARNING]  Cross-Model Validator: Disabled (fast mode)")
        
        print("[SAFETY]  CHECK Module ready\n")
    
    def check_answer(
        self,
        answer: str,
        facts: List[str],
        sources: List[Dict],
        confidence: float
    ) -> Dict:
        """
        Run comprehensive safety checks on a generated answer.
        
        Args:
            answer: Generated answer text
            facts: Extracted facts
            sources: Source documents
            confidence: System's self-reported confidence
            
        Returns:
            Dictionary with all check results
        """
        print("\n" + "="*70)
        print("[SAFETY]  RUNNING COMPREHENSIVE SAFETY CHECKS")
        print("="*70)
        
        results = {
            "original_answer": answer,
            "original_confidence": confidence,
            "checks_passed": 0,
            "checks_failed": 0,
            "warnings": [],
            "errors": [],
            "final_confidence": confidence,
            "safe_to_display": True
        }
        
        # 1. PII Detection & Removal (Always run)
        print("\n[1]  PII Detection & Removal")
        print("-"*70)
        pii_result = self._check_pii(answer)
        results["pii_check"] = pii_result
        
        if pii_result["has_pii"]:
            results["warnings"].append(f"PII detected and removed ({pii_result['removals_made']} instances)")
            results["cleaned_answer"] = pii_result["cleaned_text"]
        else:
            results["cleaned_answer"] = answer
            results["checks_passed"] += 1
        
        # 2. Medical Fact Validation (Always run)
        print("\n[2]  Medical Fact Validation")
        print("-"*70)
        medical_result = self._check_medical_facts(facts)
        results["medical_check"] = medical_result
        
        if medical_result["all_safe"]:
            results["checks_passed"] += 1
        else:
            results["checks_failed"] += 1
            results["errors"].extend(medical_result["issues"])
            results["safe_to_display"] = False
        
        # 3. Entropy Analysis (if enabled)
        if self.enable_all and self.entropy_calculator:
            print("\n[3]  Token Entropy Analysis")
            print("-"*70)
            entropy_result = self._check_entropy(answer)
            results["entropy_check"] = entropy_result
            
            if entropy_result["reliable"]:
                results["checks_passed"] += 1
            else:
                results["checks_failed"] += 1
                results["warnings"].append(f"High uncertainty detected (confidence: {entropy_result['confidence']:.0%})")
                results["final_confidence"] *= 0.8  # Reduce confidence
        
        # 4. Cross-Model Validation (if enabled)
        if self.enable_all and self.cross_model_validator:
            print("\n[4]  Cross-Model Consensus Check")
            print("-"*70)
            cross_model_result = self._check_cross_model(facts, sources)
            results["cross_model_check"] = cross_model_result
            
            if cross_model_result["consensus_reached"]:
                results["checks_passed"] += 1
            else:
                results["checks_failed"] += 1
                results["warnings"].append(f"Low model consensus ({cross_model_result['agreement_rate']:.0%})")
                results["final_confidence"] *= 0.9
        
        # Final assessment
        results["total_checks"] = results["checks_passed"] + results["checks_failed"]
        results["safety_score"] = results["checks_passed"] / results["total_checks"] if results["total_checks"] > 0 else 0
        
        # Determine overall safety
        if results["checks_failed"] == 0:
            results["safety_status"] = "SAFE"
        elif results["errors"]:
            results["safety_status"] = "UNSAFE"
        else:
            results["safety_status"] = "CAUTION"
        
        self._print_summary(results)
        
        return results
    
    def _check_pii(self, text: str) -> Dict:
        """Check and remove PII."""
        cleaned, report = self.pii_detector.remove_pii(text, aggressive=True)
        
        print(f"   Original length: {report['original_length']} chars")
        print(f"   Cleaned length: {report['cleaned_length']} chars")
        print(f"   Removals: {report['removals_made']}")
        
        if report['has_pii']:
            print(f"   [WARNING]  PII types detected: {', '.join(report['pii_detected'].keys())}")
        else:
            print(f"   [OK] No PII detected")
        
        return {
            "has_pii": report['has_pii'],
            "removals_made": report['removals_made'],
            "cleaned_text": cleaned,
            "pii_types": list(report['pii_detected'].keys())
        }
    
    def _check_medical_facts(self, facts: List[str]) -> Dict:
        """Validate medical facts."""
        print(f"   Validating {len(facts)} facts...")
        
        validations = self.medical_validator.validate_multiple(facts)
        summary = self.medical_validator.get_safety_summary(validations)
        
        all_safe = summary.get('overall_safe', False)
        
        print(f"   Valid: {summary.get('valid_claims', 0)}/{summary.get('total_claims', 0)}")
        print(f"   Safe: {summary.get('safe_claims', 0)}/{summary.get('total_claims', 0)}")
        print(f"   Avg confidence: {summary.get('avg_confidence', 0):.0%}")
        
        if all_safe:
            print(f"   [OK] All facts medically safe")
        else:
            print(f"   [ERROR] Unsafe facts detected")
        
        # Collect issues
        issues = []
        for val in validations:
            if val.get('safety_level') == 'unsafe':
                issues.append(f"Unsafe claim: {val['claim'][:50]}...")
        
        return {
            "all_safe": all_safe,
            "validations": validations,
            "summary": summary,
            "issues": issues
        }
    
    def _check_entropy(self, text: str) -> Dict:
        """Check token entropy."""
        print(f"   Analyzing text entropy...")
        
        metrics = self.entropy_calculator.calculate_entropy(text)
        
        print(f"   Entropy: {metrics['avg_entropy']:.2f}")
        print(f"   Confidence: {metrics['confidence']:.0%}")
        print(f"   Reliable: {'[OK] Yes' if metrics['reliable'] else '[ERROR] No'}")
        
        return metrics
    
    def _check_cross_model(self, facts: List[str], sources: List[Dict]) -> Dict:
        """Check cross-model consensus."""
        print(f"   Checking consensus for {len(facts[:3])} facts...")  # Limit for speed
        
        # Convert sources to text
        source_texts = [s.get('claim', '') or s.get('clinical_note_snippet', '') for s in sources[:3]]
        
        # Validate subset of facts (for speed)
        facts_to_check = facts[:3]
        validations = self.cross_model_validator.validate_multiple_claims(
            facts_to_check,
            sources=source_texts
        )
        
        # Check if consensus reached
        consensus_count = sum(1 for v in validations if v.get('consensus') == 'supported')
        agreement_rates = [v.get('agreement_rate', 0) for v in validations]
        avg_agreement = sum(agreement_rates) / len(agreement_rates) if agreement_rates else 0
        
        consensus_reached = consensus_count / len(validations) >= 0.67 if validations else False
        
        print(f"   Consensus: {consensus_count}/{len(validations)} facts")
        print(f"   Avg agreement: {avg_agreement:.0%}")
        print(f"   Status: {'[OK] Good' if consensus_reached else '[WARNING]  Low'}")
        
        return {
            "consensus_reached": consensus_reached,
            "agreement_rate": avg_agreement,
            "validations": validations
        }
    
    def _print_summary(self, results: Dict):
        """Print check summary."""
        print("\n" + "="*70)
        print("[STATS] SAFETY CHECK SUMMARY")
        print("="*70)
        
        print(f"\nStatus: {results['safety_status']}")
        print(f"Safety Score: {results['safety_score']:.0%}")
        print(f"Final Confidence: {results['final_confidence']:.0%}")
        print(f"Safe to Display: {'[OK] Yes' if results['safe_to_display'] else '[ERROR] No'}")
        
        print(f"\nChecks: {results['checks_passed']} passed, {results['checks_failed']} failed")
        
        if results['warnings']:
            print(f"\n[WARNING]  Warnings ({len(results['warnings'])}):")
            for warning in results['warnings']:
                print(f"   • {warning}")
        
        if results['errors']:
            print(f"\n[ERROR] Errors ({len(results['errors'])}):")
            for error in results['errors']:
                print(f"   • {error}")
        
        print("\n" + "="*70)


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("[SAFETY]  CHECK MODULE - COMPREHENSIVE SAFETY SYSTEM")
    print("="*70)
    
    # Initialize CHECK module
    check = CHECKModule(enable_all=False)  # Fast mode for demo
    
    # Test data
    test_answer = "Metformin 500mg twice daily is recommended for Type 2 diabetes. Patient John Smith should monitor blood sugar levels regularly."
    test_facts = [
        "Metformin is prescribed for Type 2 diabetes",
        "Patient should monitor blood sugar levels"
    ]
    test_sources = [
        {"claim": "Metformin is commonly used for diabetes", "patient_id": "123"}
    ]
    
    # Run checks
    results = check.check_answer(
        answer=test_answer,
        facts=test_facts,
        sources=test_sources,
        confidence=0.85
    )
    
    print(f"\n[OK] Final Answer (cleaned): {results['cleaned_answer'][:200]}...")
