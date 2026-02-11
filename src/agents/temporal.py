"""
Temporal Analysis Agent.

Specializes in analyzing longitudinal patient history and extracting temporal trends.
Focuses on:
- Disease progression over time
- Medication changes
- Lab value trajectories (e.g., declining kidney function)
- Sequence of clinical events
"""

from typing import List, Dict, Any
from openai import OpenAI
import os
import json
from datetime import datetime

class TemporalAgent:
    """
    Agent responsible for temporal reasoning and history synthesis.
    Works with full patient history or long-context summaries.
    """
    
    def __init__(self, records_path: str = "src/data/records/patients.json"):
        """Initialize with patient records."""
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = "llama-3.3-70b-versatile" # Good for long context
        
        # Load records (simulating access to full EHR)
        with open(records_path, 'r') as f:
            self.records = json.load(f)
            
    def analyze_history(self, query: str, patient_id: str = None) -> Dict[str, Any]:
        """
        Analyze patient history for temporal trends related to the query.
        
        Args:
            query: The user's query (e.g., "renal function decline over 5 years")
            patient_id: Specific patient to analyze (optional, defaults to first relevant match)
            
        Returns:
            Dictionary containing temporal analysis and timeline
        """
        print(f"   [TIME] Analyzing temporal trends for: {query[:50]}...")
        
        # 1. Identify relevant patient (in real app, this comes from context)
        # For demo, we'll search for the most relevant patient or use the first one
        patient = self._find_relevant_patient(query, patient_id)
        
        if not patient:
             return {
                "analysis": "No relevant patient history found.",
                "timeline": [],
                "trends": []
            }
            
        # 2. Extract longitudinal data
        history_text = self._format_longitudinal_data(patient)
        
        # 3. Perform Temporal Reasoning using LLM
        return self._reason_about_time(query, history_text)

    def _find_relevant_patient(self, query: str, patient_id: str = None) -> Dict:
        """Find the patient record to analyze."""
        if patient_id:
            for p in self.records:
                if p['id'] == patient_id:
                    return p
        
        # Simple heuristic: find patient with relevant conditions/meds
        # In production, this would use the RAG retrieval results to identify the patient
        keywords = query.lower().split()
        best_score = 0
        best_patient = None
        
        for p in self.records:
            score = 0
            text = json.dumps(p).lower()
            for kw in keywords:
                if kw in text:
                    score += 1
            if score > best_score:
                best_score = score
                best_patient = p
                
        return best_patient or self.records[0] # Default to first if no match

    def _format_longitudinal_data(self, patient: Dict) -> str:
        """Format patient data to highlight temporal sequence."""
        # Extract dates and events
        events = []
        
        # Clinical Notes (often contain dates)
        for note in patient.get('clinical_notes', []):
            events.append(f"Date: {note.get('date', 'Unknown')} - Note: {note.get('note', '')}")
            
        # Labs (simulated history)
        # In a real system, we'd have a 'labs' list with dates. 
        # Here we simulate trends based on the current snapshot if history is missing
        # For the demo, we'll utilize the narrative in clinical notes primarily.
        
        return "\n".join(events)

    def _reason_about_time(self, query: str, history_text: str) -> Dict[str, Any]:
        """Use LLM to extract trends and timeline."""
        
        system_prompt = """You are a specialist in Temporal Clinical Reasoning.
Your task is to analyze a patient's history and extract a timeline of events, trends, and progression.

Focus on:
1. Disease Progression (worsening, improving, stable)
2. Medication Changes (start dates, stop dates, dosage changes)
3. Lab Value Trajectories (increasing, decreasing)
4. Cause-and-Effect relationships over time

Output JSON format:
{
  "analysis": "Summary of the temporal trend...",
  "timeline": [
    {"date": "YYYY-MM-DD", "event": "Description"}
  ],
  "trends": [
    {"metric": "Renal Function", "trend": "Declining", "details": "Creatinine rose from 1.0 to 1.8"}
  ]
}"""

        user_prompt = f"""Query: {query}

Patient History:
{history_text}

Analyze the temporal aspects of this case."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.1, # Low temp for factual extraction
                response_format={"type": "json_object"}
            )
            
            return json.loads(response.choices[0].message.content)
            
        except Exception as e:
            print(f"   [ERROR] Temporal extraction failed: {e}")
            return {
                "analysis": "Unable to perform temporal analysis due to error.",
                "timeline": [],
                "trends": []
            }
