"""
RxNorm / OpenFDA Medical Tool.

Provides real-time access to drug information, interactions, and labeling
using the public OpenFDA API.

Capabilities:
- Drug Interaction Checking
- Black Box Warnings retrieval
- Indication & Usage retrieval
"""

import requests
from typing import Dict, List, Any
import json

class RxNormTool:
    """
    Tool for retrieving authoritative drug information from OpenFDA.
    """
    
    BASE_URL = "https://api.fda.gov/drug/label.json"
    
    def __init__(self):
        self.session = requests.Session()
    
    def search_drug(self, drug_name: str) -> Dict[str, Any]:
        """
        Search for a drug's official FDA label information.
        
        Args:
            drug_name: Generic or brand name (e.g., 'metformin', 'lisinopril')
            
        Returns:
            Dictionary with warnings, interactions, and indications.
        """
        print(f"   [EXTERNAL] Querying OpenFDA for: {drug_name}...")
        
        try:
            # Query OpenFDA for the drug label
            # We search the 'openfda.brand_name' or 'openfda.generic_name' fields
            params = {
                'search': f'openfda.brand_name:"{drug_name}"+openfda.generic_name:"{drug_name}"',
                'limit': 1
            }
            
            response = self.session.get(self.BASE_URL, params=params, timeout=5)
            
            if response.status_code != 200:
                return {"error": f"Drug not found (Status: {response.status_code})"}
                
            data = response.json()
            
            if 'results' not in data or not data['results']:
                return {"error": "No results found"}
                
            label = data['results'][0]
            
            # Extract key safety sections
            info = {
                "drug_name": drug_name,
                "boxed_warning": self._clean_text(label.get('boxed_warning', ['None'])[0]),
                "interactions": self._clean_text(label.get('drug_interactions', ['None'])[0]),
                "indications": self._clean_text(label.get('indications_and_usage', ['None'])[0]),
                "contraindications": self._clean_text(label.get('contraindications', ['None'])[0]),
                "source": "OpenFDA / DailyMed"
            }
            
            return info
            
        except Exception as e:
            print(f"   [ERROR] OpenFDA query failed: {e}")
            return {"error": str(e)}

    def check_interaction(self, drug_list: List[str]) -> List[str]:
        """
        Check for interactions between multiple drugs.
        (Simulated logic leveraging the fetched labels, as OpenFDA 
        doesn't have a direct interaction-checker endpoint)
        """
        warnings = []
        for drug in drug_list:
            info = self.search_drug(drug)
            if "error" not in info:
                # Naive check: does the drug's label mention the other drugs?
                others = [d for d in drug_list if d != drug]
                for other in others:
                    if other.lower() in info['interactions'].lower():
                        warnings.append(f"POTENTIAL INTERACTION: {drug} label mentions {other}")
        
        return warnings if warnings else ["No explicit interactions found in labels."]

    def _clean_text(self, text: str) -> str:
        """Truncate and clean text for LLM context."""
        if not text: return "None"
        # Limit length to avoid blowing up context window
        return text[:1000] + "..." if len(text) > 1000 else text

# Test
if __name__ == "__main__":
    tool = RxNormTool()
    print(json.dumps(tool.search_drug("metformin"), indent=2))
