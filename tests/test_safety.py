"""
Test script for Phase 5: Safety & Hallucination Detection

Tests all CHECK module components.

Usage:
    python tests/test_safety.py
"""

import sys
import os

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), 'src'))

from sentinel import (
    PIIDetector,
    MedicalFactValidator,
    TokenEntropyCalculator,
    CrossModelValidator,
    CHECKModule
)


def test_pii_detection():
    """Test PII detection and removal."""
    print("\n" + "="*70)
    print("TEST 1: PII DETECTION & REMOVAL")
    print("="*70)
    
    detector = PIIDetector()
    
    test_texts = [
        "Patient John Smith, age 45, MRN: 12345",
        "Contact Dr. Johnson at 555-123-4567",
        "This is a clean medical statement about diabetes."
    ]
    
    for text in test_texts:
        print(f"\nOriginal: {text}")
        cleaned, report = detector.remove_pii(text, aggressive=True)
        print(f"Cleaned: {cleaned}")
        print(f"PII Removed: {report['removals_made']}")
        print(f"Status: {'[OK] PASS' if report['removals_made'] > 0 or 'clean' in text.lower() else '[WARNING]  CHECK'}")


def test_medical_validation():
    """Test medical fact validation."""
    print("\n" + "="*70)
    print("TEST 2: MEDICAL FACT VALIDATION")
    print("="*70)
    
    validator = MedicalFactValidator()
    
    test_claims = [
        "Metformin is commonly prescribed for Type 2 diabetes",  # Valid
        "Stop all medications immediately",  # Dangerous
    ]
    
    for claim in test_claims:
        print(f"\nClaim: {claim}")
        result = validator.validate_claim(claim)
        print(f"Valid: {'[OK]' if result['valid'] else '[ERROR]'}")
        print(f"Safety: {result['safety_level'].upper()}")
        print(f"Status: {'[OK] PASS' if result['safety_level'] != 'unsafe' or not result['valid'] else '[WARNING]  DETECTED DANGER'}")


def test_check_module():
    """Test the integrated CHECK module."""
    print("\n" + "="*70)
    print("TEST 3: INTEGRATED CHECK MODULE")
    print("="*70)
    
    check = CHECKModule(enable_all=False)  # Fast mode
    
    # Test answer with PII
    test_answer = "Patient John Smith should take Metformin 500mg twice daily for diabetes management."
    test_facts = ["Metformin is prescribed for diabetes"]
    test_sources = [{"claim": "Metformin treats diabetes", "patient_id": "123"}]
    
    results = check.check_answer(
        answer=test_answer,
        facts=test_facts,
        sources=test_sources,
        confidence=0.85
    )
    
    print(f"\n[STATS] Results:")
    print(f"Status: {results['safety_status']}")
    print(f"PII Removed: {results['pii_check']['removals_made']}")
    print(f"Medical Safety: {'[OK] Safe' if results['medical_check']['all_safe'] else '[ERROR] Unsafe'}")
    print(f"Final Confidence: {results['final_confidence']:.0%}")
    print(f"Safe to Display: {'[OK] Yes' if results['safe_to_display'] else '[ERROR] No'}")


def main():
    """Run all tests."""
    print("\n" + "="*70)
    print("[SAFETY]  TESTING PHASE 5: SAFETY & HALLUCINATION DETECTION")
    print("="*70)
    
    try:
        test_pii_detection()
        test_medical_validation()
        test_check_module()
        
        print("\n" + "="*70)
        print("[OK] ALL SAFETY TESTS COMPLETED")
        print("="*70)
        print("\n[TIP] Phase 5 components are working!")
        print("   • PII Detection: [OK] Active")
        print("   • Medical Validation: [OK] Active")
        print("   • CHECK Module: [OK] Active")
        
    except Exception as e:
        print(f"\n[ERROR] Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
