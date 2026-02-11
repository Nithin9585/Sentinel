from openai import OpenAI
import os
import json
from typing import List, Dict
from dotenv import load_dotenv
from .state import AgentState, VerificationResult, Evidence

load_dotenv()

class VerifierAgent:
    """
    The Verifier Agent checks accuracy and detects hallucinations.
    
    Role: The "Quality Checker" - Validates claims against source documents
    
    Step 5 from ARCHITECTURE.md - Verifier Agent component
    """
    
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize the Verifier Agent.
        
        Args:
            model: LLM model for verification
        """
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model
    
    def verify_facts(
        self,
        facts: List[str],
        source_documents: List[Dict]
    ) -> VerificationResult:
        """
        Verify extracted facts against source documents.
        
        Args:
            facts: List of extracted facts to verify
            source_documents: Retrieved documents to check against
            
        Returns:
            VerificationResult with accuracy assessment
        """
        print(f"\n[OK] VERIFIER: Checking {len(facts)} facts against {len(source_documents)} sources")
        
        # Prepare source context
        context_parts = []
        for i, doc in enumerate(source_documents, 1):
            context_parts.append(f"Source {i} (Patient {doc['patient_id'][:8]}...):")
            context_parts.append(doc['clinical_note'])
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        # Create verification prompt
        system_prompt = """You are a medical verification AI. Your job is to check if statements are supported by the provided source documents.

For each fact, determine:
1. Is it directly supported by the sources?
2. Is it partially supported?
3. Is it unsupported or contradicted?

Guidelines:
- Be strict: only mark as supported if clearly stated in sources
- Flag any hallucinations or unsupported claims
- Consider medical safety
- Note any contradictions

Return JSON:
{
    "supported_facts": ["fact1", "fact2"],
    "unsupported_facts": ["fact3"],
    "confidence": 0.85,
    "hallucination_detected": false,
    "hallucination_details": "explanation if any",
    "safety_issues": ["issue1 if any"],
    "reasoning": "brief explanation"
}"""

        facts_str = "\n".join([f"{i}. {fact}" for i, fact in enumerate(facts, 1)])
        
        user_prompt = f"""Verify these facts against the source documents:

FACTS TO VERIFY:
{facts_str}

SOURCE DOCUMENTS:
{context}

Are these facts supported by the sources?"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1  # Low temperature for verification
            )
            
            result = json.loads(response.choices[0].message.content)
            
            # Create VerificationResult
            verification = VerificationResult(
                is_accurate=len(result.get("unsupported_facts", [])) == 0,
                confidence=result.get("confidence", 0.5),
                supported_claims=result.get("supported_facts", []),
                unsupported_claims=result.get("unsupported_facts", []),
                hallucination_detected=result.get("hallucination_detected", False),
                hallucination_details=result.get("hallucination_details"),
                safety_issues=result.get("safety_issues", [])
            )
            
            print(f"\n[STATS] Verification Results:")
            print(f"   Accurate: {verification.is_accurate}")
            print(f"   Confidence: {verification.confidence:.2f}")
            print(f"   Supported: {len(verification.supported_claims)}/{len(facts)}")
            if verification.unsupported_claims:
                print(f"   [WARNING]  Unsupported: {len(verification.unsupported_claims)}")
            if verification.hallucination_detected:
                print(f"    Hallucination detected!")
            
            return verification
            
        except Exception as e:
            print(f"[ERROR] Error during verification: {e}")
            # Return conservative result
            return VerificationResult(
                is_accurate=False,
                confidence=0.5,
                supported_claims=[],
                unsupported_claims=facts,
                hallucination_detected=True,
                hallucination_details=f"Verification failed: {str(e)}"
            )
    
    def verify_answer(
        self,
        answer: str,
        query: str,
        source_documents: List[Dict]
    ) -> VerificationResult:
        """
        Verify a generated answer against source documents.
        
        Args:
            answer: The generated answer to verify
            query: The original query
            source_documents: Source documents
            
        Returns:
            VerificationResult
        """
        print(f"\n{'='*70}")
        print(f"[OK] VERIFIER AGENT: Verifying Answer")
        print(f"{'='*70}")
        print(f"Query: {query}")
        print(f"Answer length: {len(answer)} characters")
        
        # Prepare source context
        context_parts = []
        for i, doc in enumerate(source_documents, 1):
            context_parts.append(f"Source {i}:")
            context_parts.append(doc['clinical_note'][:500])
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        # Verification prompt
        system_prompt = """You are a medical answer verification AI. Check if the answer:
1. Is supported by the provided sources
2. Correctly answers the query
3. Contains no hallucinations
4. Is medically safe

Be very strict. Flag any unsupported claims.

Return JSON:
{
    "is_accurate": true/false,
    "confidence": 0.0-1.0,
    "supported_claims": ["claim1", "claim2"],
    "unsupported_claims": ["claim3"],
    "hallucination_detected": true/false,
    "hallucination_details": "explanation",
    "safety_issues": ["issue1"],
    "improvement_suggestions": ["suggestion1"]
}"""

        user_prompt = f"""QUERY: {query}

ANSWER TO VERIFY:
{answer}

SOURCES:
{context}

Is this answer accurate and supported by the sources?"""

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
            
            result = json.loads(response.choices[0].message.content)
            
            verification = VerificationResult(
                is_accurate=result.get("is_accurate", False),
                confidence=result.get("confidence", 0.5),
                supported_claims=result.get("supported_claims", []),
                unsupported_claims=result.get("unsupported_claims", []),
                hallucination_detected=result.get("hallucination_detected", False),
                hallucination_details=result.get("hallucination_details"),
                safety_issues=result.get("safety_issues", [])
            )
            
            print(f"\n[OK] Verification Complete:")
            print(f"   Status: {'[OK] PASS' if verification.is_accurate else '[ERROR] FAIL'}")
            print(f"   Confidence: {verification.confidence:.2%}")
            print(f"   Supported claims: {len(verification.supported_claims)}")
            print(f"   Unsupported claims: {len(verification.unsupported_claims)}")
            
            if verification.hallucination_detected:
                print(f"    HALLUCINATION: {verification.hallucination_details}")
            
            if verification.safety_issues:
                print(f"     Safety issues: {len(verification.safety_issues)}")
                for issue in verification.safety_issues:
                    print(f"      - {issue}")
            
            return verification
            
        except Exception as e:
            print(f" Verification error: {e}")
            return VerificationResult(
                is_accurate=False,
                confidence=0.0,
                supported_claims=[],
                unsupported_claims=["Verification failed"],
                hallucination_detected=True,
                hallucination_details=str(e)
            )
    
    def update_state(self, state: AgentState, verification: VerificationResult) -> AgentState:
        """
        Update state with verification results.
        
        Args:
            state: Current state
            verification: Verification results
            
        Returns:
            Updated state
        """
        state["verification_results"] = verification.dict()
        state["confidence_score"] = verification.confidence
        
        if verification.hallucination_detected:
            state["hallucination_flags"].append(verification.hallucination_details or "Hallucination detected")
        
        if verification.safety_issues:
            state["safety_flags"].extend(verification.safety_issues)
        
        state["messages"].append({
            "agent": "verifier",
            "message": f"Verification: {'PASS' if verification.is_accurate else 'FAIL'} (confidence: {verification.confidence:.2f})"
        })
        
        return state


# Example usage and testing
if __name__ == "__main__":
    print("=" * 70)
    print(" VERIFIER AGENT TEST")
    print("=" * 70)
    
    verifier = VerifierAgent()
    
    # Test case: Verify facts
    test_facts = [
        "Metformin is commonly prescribed for Type 2 diabetes",
        "Lisinopril is used to treat hypertension",
        "The patient should avoid all physical activity"  # Potentially wrong
    ]
    
    test_sources = [
        {
            "patient_id": "test-123",
            "clinical_note": "Patient is a 58-year-old male with Type 2 diabetes. Currently taking Metformin 500mg twice daily. Blood pressure controlled with Lisinopril 10mg. Advised to increase physical activity and maintain healthy diet."
        }
    ]
    
    print("\n[TEST] Test: Verifying Facts\n")
    result = verifier.verify_facts(test_facts, test_sources)
    
    print(f"\nResults:")
    print(f"  Accurate: {result.is_accurate}")
    print(f"  Confidence: {result.confidence}")
    print(f"  Supported: {result.supported_claims}")
    print(f"  Unsupported: {result.unsupported_claims}")
    print(f"  Hallucination: {result.hallucination_detected}")
