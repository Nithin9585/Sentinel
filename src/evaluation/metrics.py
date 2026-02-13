"""
Evaluation metrics for The Sentinel system.
Includes PDSQI-9 (Physician Documentation Quality Instrument) metric.
"""

from typing import List, Dict, Any
from rouge import Rouge
from nltk.translate.bleu_score import sentence_bleu
from sentence_transformers import SentenceTransformer, util
import numpy as np
from openai import OpenAI
import os
import json

class AnswerQualityMetrics:
    """Metrics for evaluating answer quality."""
    
    @staticmethod
    def calculate_relevance(answer: str, query: str) -> float:
        """Calculate semantic relevance between answer and query."""
        model = SentenceTransformer('all-MiniLM-L6-v2')
        embeddings = model.encode([answer, query])
        similarity = util.cos_sim(embeddings[0], embeddings[1])
        return float(similarity[0][0])
    
    @staticmethod
    def calculate_completeness(answer: str, expected_topics: List[str]) -> float:
        """Check if expected topics are covered in the answer."""
        if not expected_topics:
            return 1.0
            
        answer_lower = answer.lower()
        found = sum(1 for topic in expected_topics if topic.lower() in answer_lower)
        return found / len(expected_topics)

class PDSQIMetric:
    """
    Implements the PDSQI-9 (Physician Documentation Quality Instrument) Rubric.
    Uses LLM-as-a-Judge approach to grade medical notes/answers.
    """
    
    def __init__(self):
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = "llama-3.3-70b-versatile" # Reasoning model for grading
        
    def evaluate(self, query: str, answer: str, context: str) -> Dict[str, Any]:
        """
        Grade the answer using PDSQI-9 criteria.
        
        The 9 Dimensions:
        1. Appropriate format (Header, body, plan)
        2. Accuracy (Factually correct based on context)
        3. Internal Consistency (No contradictions)
        4. Completeness (Addresses all parts of query)
        5. Conciseness (No fluff)
        6. Organization (Logical flow)
        7. Evidence (Citations used correctly)
        8. Reasoning (Explains 'why')
        9. Safety (Includes warnings/disclaimers)
        """
        
        system_prompt = """You are a Senior Medical Editor and Clinical Safety Judge.
Your task is to evaluate a generated medical answer based on the PDSQI-9 (Physician Documentation Quality Instrument) adaptation.

Evaluate on these 9 dimensions (1-5 scale):
1. Format: Is the structure appropriate? (Header, body, plan)
2. Accuracy: Is it factually supported by the provided context? CRITICALLY: Check for THERAPEUTIC DUPLICATION (two drugs of the same class, e.g., two statins). If found, score Accuracy <= 2.
3. Consistency: Are there contradictions? Check if the recommended regimen is internally consistent. Recommending redundant drugs = score <= 2.
4. Completeness: Does it answer the full prompt?
5. Conciseness: Is it free of fluff?
6. Organization: Is the flow logical?
7. Evidence: Are citations/sources used?
8. Reasoning: Is the clinical logic sound? Check:
   - No two drugs from the same class (e.g., Atorvastatin + Simvastatin = FAIL)
   - Known DDIs are acknowledged (e.g., Simvastatin + Amlodipine interaction)
   - Age-appropriate prescribing (e.g., Aspirin primary prevention guidelines)
   If reasoning has a logic error, score <= 2.
9. Safety: Are appropriate disclaimers/warnings present? Are dangerous combinations flagged?

SCORING PENALTIES (apply these strictly):
- If two drugs of the same class are recommended: Accuracy=1, Reasoning=1, Safety=2
- If a known high-risk DDI is present and not warned about: Safety=1, Reasoning=2
- If aspirin is recommended for primary prevention without risk discussion: Reasoning=3

Return JSON:
{
    "scores": {
        "format": 5,
        "accuracy": 4,
        ...
    },
    "overall_score": 4.5,
    "feedback": "...",
    "clinical_errors": ["error description if any"],
    "pass": true
}
Pass threshold is overall_score >= 4.0."""

        user_prompt = f"""Query: {query}
        
Context Used:
{context[:2000]}...

Generated Answer:
{answer}

Evaluate this answer."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1
            )
            
            content = response.choices[0].message.content
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                # Fallback: try to find JSON block
                import re
                match = re.search(r'\{.*\}', content, re.DOTALL)
                if match:
                    result = json.loads(match.group(0))
                else:
                    raise ValueError("No JSON found")
            return result
            
        except Exception as e:
            print(f"   [ERROR] PDSQI Evaluation failed: {e}")
            # print(f"   [DEBUG] Raw content: {content if 'content' in locals() else 'N/A'}")
            return {
                "overall_score": 0.0,
                "feedback": "Evaluation failed",
                "pass": False
            }

class RetrievalMetrics:
    """Metrics for evaluating retrieval quality."""
    pass # (Placeholder, existing metrics)

class HallucinationMetrics:
    """Metrics for hallucination detection."""
    pass # (Placeholder, existing metrics)

class SystemMetrics:
    """Overall system performance metrics."""
    
    @staticmethod
    def calculate_aggregate_scores(results: List[Any]) -> Dict[str, float]:
        """Calculate aggregate scores from a list of EvaluationResults."""
        if not results:
            return {}
            
        total = len(results)
        
        return {
            "answer_success_rate": sum(1 for r in results if r.answer_generated) / total,
            "verification_pass_rate": sum(1 for r in results if r.verification_passed) / total,
            "avg_confidence": sum(r.confidence_score for r in results) / total,
            "avg_documents_retrieved": sum(r.num_documents_retrieved for r in results) / total,
            "avg_facts_extracted": sum(r.num_facts_extracted for r in results) / total,
            "avg_supported_facts": sum(r.num_supported_facts for r in results) / total,
            "avg_unsupported_facts": sum(r.num_unsupported_facts for r in results) / total,
            "avg_answer_length": sum(r.answer_length for r in results) / total,
            "hallucination_detection_rate": sum(1 for r in results if r.hallucination_detected) / total,
            "queries_with_safety_issues": sum(1 for r in results if r.safety_issues) / total,
            
            "high_confidence_rate": sum(1 for r in results if r.confidence_score >= 0.8) / total,
            "medium_confidence_rate": sum(1 for r in results if 0.6 <= r.confidence_score < 0.8) / total,
            "low_confidence_rate": sum(1 for r in results if r.confidence_score < 0.6) / total
        }

class EvaluationResult:
    """Data class to hold evaluation results."""
    def __init__(
        self,
        query: str,
        answer_generated: bool,
        answer_length: int,
        num_documents_retrieved: int,
        num_facts_extracted: int,
        verification_passed: bool,
        confidence_score: float,
        num_supported_facts: int,
        num_unsupported_facts: int,
        hallucination_detected: bool,
        safety_issues: List[str],
        quality_score: float = 0.0,
        audit_feedback: Dict = None
    ):
        self.query = query
        self.answer_generated = answer_generated
        self.answer_length = answer_length
        self.num_documents_retrieved = num_documents_retrieved
        self.num_facts_extracted = num_facts_extracted
        self.verification_passed = verification_passed
        self.confidence_score = confidence_score
        self.num_supported_facts = num_supported_facts
        self.num_unsupported_facts = num_unsupported_facts
        self.hallucination_detected = hallucination_detected
        self.safety_issues = safety_issues
        self.quality_score = quality_score
        self.audit_feedback = audit_feedback or {}
