"""
Sentinel Safety Module - CHECK (Comprehensive Health & Evidence Consistency Keeper)

Provides multi-layered safety and hallucination detection for medical AI outputs.

Components:
- Token Entropy Calculator: Detects model uncertainty
- Cross-Model Validator: Checks consensus across models
- Medical Fact Validator: Validates medical accuracy
- PII Detector: Ensures HIPAA compliance
- CHECK Module: Integrated safety system
"""

from .token_entropy import TokenEntropyCalculator
from .cross_model_validator import CrossModelValidator
from .medical_validator import MedicalFactValidator
from .pii_detector import PIIDetector
from .check_module import CHECKModule

__all__ = [
    'TokenEntropyCalculator',
    'CrossModelValidator',
    'MedicalFactValidator',
    'PIIDetector',
    'CHECKModule'
]
