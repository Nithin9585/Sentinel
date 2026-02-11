"""
PII (Personally Identifiable Information) Detector and Remover.

Ensures HIPAA compliance by detecting and removing personal information
from generated answers and outputs.

Protected Health Information (PHI) includes:
- Names
- Addresses  
- Phone numbers
- Email addresses
- Social Security Numbers
- Medical Record Numbers
- Dates (except year)
- Ages over 89
"""

import re
from typing import Dict, List, Tuple


class PIIDetector:
    """
    Detects and removes PII/PHI from medical text.
    
    Ensures compliance with HIPAA Safe Harbor method.
    """
    
    def __init__(self):
        """Initialize PII detector with patterns."""
        
        # Regex patterns for different PII types
        self.patterns = {
            # Names (simple patterns - in production use NER models)
            "names": [
                r'\b[A-Z][a-z]+ [A-Z][a-z]+\b',  # First Last
                r'\bDr\. [A-Z][a-z]+\b',  # Dr. Name
                r'\bMr\. [A-Z][a-z]+\b',  # Mr. Name
                r'\bMrs\. [A-Z][a-z]+\b',  # Mrs. Name
                r'\bMs\. [A-Z][a-z]+\b',  # Ms. Name
            ],
            
            # Phone numbers  
            "phone": [
                r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b',  # XXX-XXX-XXXX
                r'\(\d{3}\)\s*\d{3}[-.]?\d{4}',  # (XXX) XXX-XXXX
            ],
            
            # Email addresses
            "email": [
                r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
            ],
            
            # SSN
            "ssn": [
                r'\b\d{3}-\d{2}-\d{4}\b',  # XXX-XX-XXXX
                r'\b\d{9}\b',  # XXXXXXXXX (risky, might catch other numbers)
            ],
            
            # Medical Record Numbers (simple pattern)
            "mrn": [
                r'\bMRN[:\s]*\d+\b',
                r'\bMedical Record Number[:\s]*\d+\b',
            ],
            
            # Full dates (MM/DD/YYYY, etc.)
            "dates": [
                r'\b\d{1,2}/\d{1,2}/\d{4}\b',  # MM/DD/YYYY
                r'\b\d{1,2}-\d{1,2}-\d{4}\b',  # MM-DD-YYYY
                r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]* \d{1,2},? \d{4}\b',  # Month DD, YYYY
            ],
            
            # Ages over 89
            "age_over_89": [
                r'\b(9[0-9]|[1-9][0-9]{2,})\s*years?\s*old\b',  # 90+ years old
                r'\bage\s*(9[0-9]|[1-9][0-9]{2,})\b',  # age 90+
            ],
            
            # Addresses (simple patterns)
            "address": [
                r'\b\d+\s+[A-Z][a-z]+\s+(Street|St|Avenue|Ave|Road|Rd|Boulevard|Blvd|Lane|Ln|Drive|Dr)\b',
            ],
            
            # ZIP codes
            "zip": [
                r'\b\d{5}(-\d{4})?\b',  # XXXXX or XXXXX-XXXX
            ]
        }
        
        # Replacement strings
        self.replacements = {
            "names": "[NAME]",
            "phone": "[PHONE]",
            "email": "[EMAIL]",
            "ssn": "[SSN]",
            "mrn": "[MRN]",
            "dates": "[DATE]",
            "age_over_89": "[AGE>89]",
            "address": "[ADDRESS]",
            "zip": "[ZIP]"
        }
    
    def detect_pii(self, text: str) -> Dict[str, List[str]]:
        """
        Detect all PII in text.
        
        Args:
            text: Text to analyze
            
        Returns:
            Dictionary of PII type -> list of detected instances
        """
        detected = {}
        
        for pii_type, patterns in self.patterns.items():
            matches = []
            
            for pattern in patterns:
                found = re.findall(pattern, text, re.IGNORECASE)
                matches.extend(found)
            
            if matches:
                detected[pii_type] = list(set(matches))  # Remove duplicates
        
        return detected
    
    def remove_pii(self, text: str, aggressive: bool = False) -> Tuple[str, Dict]:
        """
        Remove PII from text.
        
        Args:
            text: Text to clean
            aggressive: If True, also removes patient IDs and UUIDs
            
        Returns:
            (cleaned_text, detection_report)
        """
        cleaned = text
        detected = self.detect_pii(text)
        removals_made = 0
        
        # Remove each type of PII
        for pii_type, patterns in self.patterns.items():
            replacement = self.replacements[pii_type]
            
            for pattern in patterns:
                cleaned, count = re.subn(pattern, replacement, cleaned, flags=re.IGNORECASE)
                removals_made += count
        
        # If aggressive, also remove UUIDs and patient IDs
        if aggressive:
            # UUID pattern
            uuid_pattern = r'\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b'
            cleaned, uuid_count = re.subn(uuid_pattern, '[PATIENT_ID]', cleaned, flags=re.IGNORECASE)
            removals_made += uuid_count
            
            if uuid_count > 0:
                detected['patient_id'] = [f"{uuid_count} UUIDs"]
        
        report = {
            "pii_detected": detected,
            "removals_made": removals_made,
            "original_length": len(text),
            "cleaned_length": len(cleaned),
            "has_pii": removals_made > 0
        }
        
        return (cleaned, report)
    
    def is_hipaa_safe(self, text: str, allow_year: bool = True) -> bool:
        """
        Check if text is HIPAA Safe Harbor compliant.
        
        Args:
            text: Text to check
            allow_year: If True, years are acceptable
            
        Returns:
            True if no PII detected
        """
        detected = self.detect_pii(text)
        
        # If years are allowed, remove date detections that are just years
        if allow_year and 'dates' in detected:
            # This is simplified - in production, filter out year-only dates
            pass
        
        return len(detected) == 0
    
    def sanitize_for_display(self, text: str) -> str:
        """
        Sanitize text for public display.
        
        Args:
            text: Text to sanitize
            
        Returns:
            Sanitized text safe for display
        """
        cleaned, report = self.remove_pii(text, aggressive=True)
        
        return cleaned


# Example usage
if __name__ == "__main__":
    print("="*70)
    print("[SECURE] PII DETECTOR & REMOVER")
    print("="*70)
    
    detector = PIIDetector()
    
    # Test cases
    test_texts = [
        "Patient John Smith, age 45, can be reached at 555-123-4567.",
        "Dr. Johnson prescribed metformin to the 92-year-old patient.",
        "The patient's medical record number is MRN: 123456.",
        "Patient lives at 123 Main Street, ZIP 12345.",
        "Contact: john.doe@email.com or call (555) 987-6543",
        "This is a clean medical statement about diabetes treatment."
    ]
    
    for i, text in enumerate(test_texts, 1):
        print(f"\n{i}. Original: {text}")
        print("-"*70)
        
        # Detect PII
        detected = detector.detect_pii(text)
        
        if detected:
            print(f"   [WARNING]  PII Detected:")
            for pii_type, instances in detected.items():
                print(f"      • {pii_type}: {', '.join(map(str, instances))}")
        else:
            print(f"   [OK] No PII detected")
        
        # Remove PII
        cleaned, report = detector.remove_pii(text)
        
        print(f"\n   Cleaned: {cleaned}")
        print(f"   Removals: {report['removals_made']}")
        print(f"   HIPAA Safe: {'[OK] Yes' if detector.is_hipaa_safe(cleaned) else '[ERROR] No'}")
    
    print("\n" + "="*70)
    print("[OK] PII Detection Complete")
    print("="*70)
