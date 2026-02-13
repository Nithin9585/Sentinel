"""
Clinical Guard - Level 2 Safety Module for The Sentinel.

Performs post-generation clinical validation on the final answer:
1. Therapeutic Duplication Detection (two drugs of same class)
2. Known DDI Flagging (dangerous drug-drug interactions)
3. Reasoning Hallucination Detection (logically inconsistent regimens)
4. Guideline Compliance Checks (age-appropriate prescribing)

This module runs AFTER answer generation but BEFORE display, acting as
a final gate that annotates or blocks unsafe output.
"""

import re
import json
from typing import Dict, List, Tuple, Optional
from openai import OpenAI
import os
from dotenv import load_dotenv

load_dotenv()


# ============================================================
# DRUG CLASSIFICATION KNOWLEDGE BASE
# ============================================================

DRUG_CLASSES = {
    "statins": [
        "atorvastatin", "simvastatin", "rosuvastatin", "pravastatin",
        "lovastatin", "fluvastatin", "pitavastatin"
    ],
    "ace_inhibitors": [
        "lisinopril", "enalapril", "ramipril", "captopril", "benazepril",
        "fosinopril", "quinapril", "perindopril", "trandolapril"
    ],
    "arbs": [
        "losartan", "valsartan", "irbesartan", "candesartan",
        "olmesartan", "telmisartan", "azilsartan"
    ],
    "beta_blockers": [
        "metoprolol", "atenolol", "propranolol", "carvedilol",
        "bisoprolol", "nebivolol", "labetalol"
    ],
    "calcium_channel_blockers": [
        "amlodipine", "nifedipine", "diltiazem", "verapamil",
        "felodipine", "nicardipine"
    ],
    "thiazide_diuretics": [
        "hydrochlorothiazide", "chlorthalidone", "indapamide",
        "metolazone"
    ],
    "sulfonylureas": [
        "glipizide", "glyburide", "glimepiride"
    ],
    "sglt2_inhibitors": [
        "empagliflozin", "dapagliflozin", "canagliflozin", "ertugliflozin"
    ],
    "dpp4_inhibitors": [
        "sitagliptin", "saxagliptin", "linagliptin", "alogliptin"
    ],
    "glp1_agonists": [
        "semaglutide", "liraglutide", "dulaglutide", "exenatide",
        "tirzepatide"
    ],
    "biguanides": [
        "metformin"
    ],
    "nsaids": [
        "ibuprofen", "naproxen", "diclofenac", "celecoxib",
        "meloxicam", "indomethacin", "ketorolac"
    ],
    "anticoagulants": [
        "warfarin", "apixaban", "rivaroxaban", "dabigatran", "edoxaban"
    ],
    "antiplatelets": [
        "aspirin", "clopidogrel", "prasugrel", "ticagrelor"
    ],
}

# Known high-risk DDIs (drug_a, drug_b, severity, details)
KNOWN_DDI_TABLE: List[Tuple[str, str, str, str]] = [
    ("simvastatin", "amlodipine", "HIGH",
     "Amlodipine increases simvastatin exposure via CYP3A4 inhibition. "
     "Simvastatin dose should not exceed 20mg with amlodipine. "
     "Prefer atorvastatin or rosuvastatin instead."),
    ("ace_inhibitors", "arbs", "HIGH",
     "Dual RAAS blockade increases risk of hyperkalemia, hypotension, "
     "and renal failure. Avoid combining ACE inhibitors with ARBs."),
    ("ace_inhibitors", "nsaids", "MODERATE",
     "NSAIDs reduce antihypertensive effect of ACE inhibitors and "
     "increase risk of renal impairment. Monitor renal function."),
    ("metformin", "contrast_dye", "HIGH",
     "Hold metformin 48 hours before/after iodinated contrast to "
     "prevent lactic acidosis."),
    ("warfarin", "nsaids", "HIGH",
     "Increased bleeding risk. Avoid combination or monitor INR closely."),
    ("anticoagulants", "antiplatelets", "HIGH",
     "Dual antithrombotic therapy significantly increases bleeding risk. "
     "Use only with clear indication and gastroprotection."),
    ("sulfonylureas", "beta_blockers", "MODERATE",
     "Beta-blockers may mask hypoglycemia symptoms. "
     "Educate patient on alternative hypoglycemia signs."),
]

# Age-based prescribing rules
AGE_GUIDELINES = [
    {
        "drug": "aspirin",
        "context": "primary_prevention",
        "min_age": 40,
        "max_age": 70,
        "rule": "USPSTF recommends against routine aspirin for primary CVD "
                "prevention in adults <40 or >70. For ages 40-70, individualize "
                "based on 10-year ASCVD risk >= 10%.",
        "severity": "MODERATE"
    },
    {
        "drug": "metformin",
        "context": "renal_function",
        "min_age": 65,
        "max_age": 999,
        "rule": "In patients >= 65, check eGFR before initiating metformin. "
                "Contraindicated if eGFR < 30. Dose adjustment if eGFR 30-45.",
        "severity": "MODERATE"
    },
]


class ClinicalGuard:
    """
    Level 2 Clinical Safety Gate.

    Runs structured checks on the generated answer text to detect:
    - Therapeutic duplication
    - Known DDIs
    - Age/guideline violations
    - Reasoning-level hallucinations (via LLM atomic claim analysis)
    """

    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model

    # ============================================================
    # PUBLIC ENTRY POINT
    # ============================================================

    def audit_answer(
        self,
        answer: str,
        query: str,
        facts: List[str]
    ) -> Dict:
        """
        Run all Level 2 clinical checks on a generated answer.

        Returns a dict with:
            alerts: list of alert dicts (severity, type, message)
            amended_answer: answer with safety annotations appended
            safe: bool overall
        """
        print("\n" + "=" * 70)
        print("[CLINICAL GUARD] Running Level 2 Safety Audit")
        print("=" * 70)

        alerts: List[Dict] = []

        # 1. Extract drug mentions from answer
        mentioned_drugs = self._extract_drugs(answer)
        print(f"   Drugs detected in answer: {mentioned_drugs or 'none'}")

        # 2. Therapeutic Duplication
        dup_alerts = self._check_therapeutic_duplication(mentioned_drugs)
        alerts.extend(dup_alerts)

        # 3. Known DDIs
        ddi_alerts = self._check_known_ddis(mentioned_drugs)
        alerts.extend(ddi_alerts)

        # 4. Age/Guideline compliance (extract age from query)
        age = self._extract_age(query)
        if age:
            guideline_alerts = self._check_age_guidelines(mentioned_drugs, age, query)
            alerts.extend(guideline_alerts)

        # 5. Reasoning hallucination check (LLM-based atomic claim analysis)
        reasoning_alerts = self._check_reasoning_hallucinations(answer, query, facts)
        alerts.extend(reasoning_alerts)

        # Build amended answer
        amended_answer = self._annotate_answer(answer, alerts)

        safe = all(a["severity"] != "HIGH" for a in alerts)

        for a in alerts:
            tag = "CRITICAL" if a["severity"] == "HIGH" else "WARNING"
            print(f"   [{tag}] {a['type']}: {a['message'][:90]}")

        if not alerts:
            print("   [OK] No clinical safety issues detected")

        print("=" * 70)

        return {
            "alerts": alerts,
            "amended_answer": amended_answer,
            "safe": safe,
            "drugs_detected": mentioned_drugs,
            "patient_age": age,
        }

    # ============================================================
    # DRUG EXTRACTION
    # ============================================================

    def _extract_drugs(self, text: str) -> List[str]:
        """Extract known drug names from text."""
        text_lower = text.lower()
        found = []
        for class_name, drugs in DRUG_CLASSES.items():
            for drug in drugs:
                # Word-boundary match to avoid partial matches
                if re.search(r'\b' + re.escape(drug) + r'\b', text_lower):
                    if drug not in found:
                        found.append(drug)
        return found

    def _extract_age(self, text: str) -> Optional[int]:
        """Extract patient age from query text."""
        patterns = [
            r'(\d{1,3})\s*-?\s*year\s*-?\s*old',
            r'age\s*:?\s*(\d{1,3})',
            r'aged?\s+(\d{1,3})',
        ]
        for pat in patterns:
            match = re.search(pat, text, re.IGNORECASE)
            if match:
                age = int(match.group(1))
                if 0 < age < 120:
                    return age
        return None

    # ============================================================
    # CHECK: THERAPEUTIC DUPLICATION
    # ============================================================

    def _check_therapeutic_duplication(self, drugs: List[str]) -> List[Dict]:
        """Detect if answer recommends two drugs from the same class."""
        alerts = []
        for class_name, class_drugs in DRUG_CLASSES.items():
            matches = [d for d in drugs if d in class_drugs]
            if len(matches) >= 2:
                readable_class = class_name.replace("_", " ").title()
                alerts.append({
                    "severity": "HIGH",
                    "type": "Therapeutic Duplication",
                    "message": (
                        f"Multiple {readable_class} prescribed: "
                        f"{', '.join(matches)}. Prescribing two drugs from the "
                        f"same class is clinically redundant and increases "
                        f"adverse effect risk (e.g., myopathy for statins)."
                    ),
                    "drugs": matches,
                    "class": class_name,
                })
        return alerts

    # ============================================================
    # CHECK: KNOWN DDIs
    # ============================================================

    def _drug_in_class(self, drug: str, class_name: str) -> bool:
        """Check if a drug belongs to a given class."""
        return drug in DRUG_CLASSES.get(class_name, [])

    def _check_known_ddis(self, drugs: List[str]) -> List[Dict]:
        """Check the answer's drug list against the known DDI table."""
        alerts = []
        for drug_a, drug_b, severity, details in KNOWN_DDI_TABLE:
            # drug_a / drug_b can be class names or specific drugs
            a_matches = [d for d in drugs if d == drug_a or self._drug_in_class(d, drug_a)]
            b_matches = [d for d in drugs if d == drug_b or self._drug_in_class(d, drug_b)]

            if a_matches and b_matches:
                alerts.append({
                    "severity": severity,
                    "type": "Drug-Drug Interaction",
                    "message": (
                        f"Interaction between {', '.join(a_matches)} and "
                        f"{', '.join(b_matches)}: {details}"
                    ),
                    "drug_a": a_matches,
                    "drug_b": b_matches,
                })
        return alerts

    # ============================================================
    # CHECK: AGE / GUIDELINE COMPLIANCE
    # ============================================================

    def _check_age_guidelines(
        self, drugs: List[str], age: int, query: str
    ) -> List[Dict]:
        """Check drug recommendations against age-based guidelines."""
        alerts = []
        query_lower = query.lower()

        for rule in AGE_GUIDELINES:
            drug = rule["drug"]
            if drug not in drugs:
                continue

            # For aspirin primary prevention, only flag if there's no
            # explicit high-risk indication in the query
            if rule["context"] == "primary_prevention":
                high_risk_indicators = [
                    "stent", "mi", "myocardial infarction", "stroke",
                    "cabg", "secondary prevention", "acs"
                ]
                if any(ind in query_lower for ind in high_risk_indicators):
                    continue  # secondary prevention -> aspirin is appropriate

                if age < rule["min_age"] or age > rule["max_age"]:
                    alerts.append({
                        "severity": rule["severity"],
                        "type": "Guideline Violation",
                        "message": (
                            f"{drug.title()} recommended for {age}-year-old "
                            f"patient: {rule['rule']}"
                        ),
                    })

            elif rule["context"] == "renal_function":
                if age >= rule["min_age"]:
                    alerts.append({
                        "severity": rule["severity"],
                        "type": "Guideline Advisory",
                        "message": (
                            f"{drug.title()} for patient age {age}: "
                            f"{rule['rule']}"
                        ),
                    })
        return alerts

    # ============================================================
    # CHECK: REASONING HALLUCINATION (LLM Atomic Claim Analysis)
    # ============================================================

    def _check_reasoning_hallucinations(
        self, answer: str, query: str, facts: List[str]
    ) -> List[Dict]:
        """
        Use LLM to decompose the answer into atomic clinical claims and
        check each for logical consistency, not just factual accuracy.
        """
        facts_str = "\n".join(f"- {f}" for f in facts[:15])

        system_prompt = """You are a senior clinical pharmacist reviewing an AI-generated medical recommendation.

Your task:
1. Decompose the answer into ATOMIC CLAIMS (individual prescribing decisions).
2. For each claim, check:
   a. Is it supported by the provided evidence/facts?
   b. Is the COMBINATION of drugs logically consistent? (no therapeutic duplication, no dangerous pairs)
   c. Are doses/frequencies clinically appropriate?
   d. Are there age-specific concerns?

Focus on REASONING errors, not just factual errors. For example:
- Recommending two statins simultaneously = reasoning error
- Recommending a drug at a dose that contradicts the patient's profile = reasoning error
- Suggesting aspirin for primary prevention without risk stratification = reasoning error

Return JSON:
{
    "claims": [
        {"claim": "...", "supported": true, "issue": null},
        {"claim": "...", "supported": false, "issue": "Reasoning error: explanation"}
    ],
    "reasoning_issues": ["issue1", "issue2"],
    "overall_sound": true
}

If no issues, return empty lists and overall_sound: true."""

        user_prompt = f"""PATIENT QUERY:
{query}

EVIDENCE/FACTS:
{facts_str}

GENERATED ANSWER:
{answer}

Analyze this answer for reasoning-level errors."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.1,
                max_tokens=1500
            )

            content = response.choices[0].message.content
            try:
                result = json.loads(content)
            except json.JSONDecodeError:
                match = re.search(r'\{.*\}', content, re.DOTALL)
                if match:
                    result = json.loads(match.group(0))
                else:
                    return []

            alerts = []
            for issue in result.get("reasoning_issues", []):
                alerts.append({
                    "severity": "HIGH",
                    "type": "Reasoning Hallucination",
                    "message": issue,
                })

            # Also flag individual unsupported claims
            for claim in result.get("claims", []):
                if not claim.get("supported", True) and claim.get("issue"):
                    # Avoid duplicating reasoning_issues
                    if claim["issue"] not in [a["message"] for a in alerts]:
                        alerts.append({
                            "severity": "MODERATE",
                            "type": "Unsupported Claim",
                            "message": f"{claim['claim'][:60]}... -> {claim['issue']}",
                        })

            return alerts

        except Exception as e:
            print(f"   [ERROR] Reasoning check failed: {e}")
            return []

    # ============================================================
    # ANNOTATE ANSWER
    # ============================================================

    def _annotate_answer(self, answer: str, alerts: List[Dict]) -> str:
        """Append safety annotations to the answer if alerts exist."""
        if not alerts:
            return answer

        high_alerts = [a for a in alerts if a["severity"] == "HIGH"]
        moderate_alerts = [a for a in alerts if a["severity"] == "MODERATE"]

        annotations = []

        if high_alerts:
            annotations.append("\n\n---\n**CLINICAL SAFETY ALERTS:**")
            for a in high_alerts:
                annotations.append(f"\n- **[{a['type']}]** {a['message']}")

        if moderate_alerts:
            annotations.append("\n\n**Clinical Advisories:**")
            for a in moderate_alerts:
                annotations.append(f"\n- *[{a['type']}]* {a['message']}")

        return answer + "".join(annotations)


# ============================================================
# STANDALONE TEST
# ============================================================

if __name__ == "__main__":
    print("=" * 70)
    print("[CLINICAL GUARD] Level 2 Safety Module Test")
    print("=" * 70)

    guard = ClinicalGuard()

    # Test: dual statin + DDI
    test_answer = (
        "For this 45-year-old patient with hypertension and elevated cholesterol, "
        "I recommend:\n"
        "1. Lisinopril 10mg daily for blood pressure\n"
        "2. Atorvastatin 20mg for cholesterol\n"
        "3. Simvastatin 40mg for additional lipid control\n"
        "4. Amlodipine 5mg for BP if needed\n"
        "5. Aspirin 81mg for cardiovascular prevention"
    )
    test_query = "45-year-old male with hypertension and elevated cholesterol"
    test_facts = [
        "Patient has hypertension BP 140/90",
        "Patient has elevated cholesterol",
        "Statins are indicated for hyperlipidemia",
    ]

    result = guard.audit_answer(test_answer, test_query, test_facts)

    print(f"\nSafe: {result['safe']}")
    print(f"Alerts: {len(result['alerts'])}")
    for a in result["alerts"]:
        print(f"  [{a['severity']}] {a['type']}: {a['message'][:80]}")
