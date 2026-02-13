import sys
import os
from typing import List, Dict
from openai import OpenAI
import json
from dotenv import load_dotenv

# Add parent directory to path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from retrieval.hybrid_rag import HybridRAG
from tools.rxnorm import RxNormTool
from .state import AgentState, Evidence

load_dotenv()

class ResearcherAgent:
    """
    The Researcher Agent retrieves and extracts relevant medical information.
    
    Role: The "Data Collector" - Searches, retrieves, and extracts facts
    Capabilities:
    1. Internal Retrieval (Hybrid RAG) for patient records
    2. Deep Research (OpenFDA/RxNorm) for drug information
    
    Step 5 from ARCHITECTURE.md - Researcher Agent component
    """
    
    def __init__(
        self,
        records_path: str = "src/data/records/patients.json",
        model: str = "llama-3.3-70b-versatile"
    ):
        """
        Initialize the Researcher Agent.
        
        Args:
            records_path: Path to patient records for RAG
            model: LLM model for fact extraction
        """
        print("\n Initializing Researcher Agent...")
        
        # Initialize Hybrid RAG system
        self.rag = HybridRAG(records_path)
        
        # Initialize External Tools
        self.tool_rxnorm = RxNormTool()
        
        # Initialize LLM for fact extraction
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model
        
        print("Researcher Agent ready")
    
    def retrieve_context(self, query: str, top_k: int = 5) -> List[Dict]:
        """
        Retrieve relevant patient records using Hybrid RAG.
        
        Args:
            query: The search query
            top_k: Number of results to retrieve
            
        Returns:
            List of retrieved documents with metadata
        """
        print(f"\n RESEARCHER: Retrieving context for query")
        print(f"   Query: {query}")
        
        results = self.rag.hybrid_search(query, top_k=top_k)
        
        print(f"   Retrieved: {results['num_final_results']} documents")
        
        return results['results']
    
    def extract_facts(self, query: str, documents: List[Dict]) -> List[str]:
        """
        Extract key medical facts from retrieved documents.
        """
        print(f"\n[STATS] RESEARCHER: Extracting facts from {len(documents)} documents")
        
        # Prepare context from documents
        context_parts = []
        for i, doc in enumerate(documents, 1):
            # Check if this is an external document
            source = doc.get("source", "Internal EHR")
            if source == "Internal EHR":
                context_parts.append(f"Document {i} (Patient {doc.get('patient_id', 'Unknown')[:8]}...):")
                context_parts.append(f"Diagnosis: {doc.get('metadata', {}).get('diagnosis', 'N/A')}")
                context_parts.append(f"Clinical Note: {doc.get('clinical_note', '')}")
            else:
                context_parts.append(f"Document {i} (EXTERNAL SOURCE: {source}):")
                context_parts.append(f"Content: {doc.get('claim', '')}")
            
            context_parts.append("")
        
        context = "\n".join(context_parts)
        
        # Create prompt for fact extraction
        system_prompt = """You are a medical information extraction AI. Your job is to extract key medical facts.
        
Guidelines:
- Extract specific, factual medical information
- Focus on treatments, diagnoses, medications, lab values
- For FDA/Drug labels, extract WARNINGS and INTERACTIONS specifically
- Each fact should be clear and concise
- Include source attribution when possible (e.g., "According to FDA label...")

Return a JSON object: {"facts": ["Fact 1", "Fact 2"]}"""

        user_prompt = f"""Query: {query}

Extract relevant medical facts from these notes/documents:

{context}
"""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.2
            )
            
            result = json.loads(response.choices[0].message.content)
            facts = result.get("facts", [])
            
            print(f"   Extracted {len(facts)} facts:")
            for i, fact in enumerate(facts[:5], 1):
                print(f"      {i}. {fact[:80]}...")
            
            return facts
            
        except Exception as e:
            print(f"[ERROR] Error extracting facts: {e}")
            return [doc.get('clinical_note', '')[:200] for doc in documents[:3]]
    
    def generate_evidence(self, query: str, documents: List[Dict]) -> List[Evidence]:
        """Create evidence objects for citations."""
        evidence_list = []
        
        for doc in documents:
            ev_source = doc.get("source", "Internal EHR")
            
            if ev_source == "Internal EHR":
                evidence = Evidence(
                    patient_id=doc.get('patient_id', 'Unknown'),
                    clinical_note_snippet=doc.get('clinical_note', '')[:200],
                    relevance_score=doc.get('rrf_score', 1.0),
                    claim="Retrieved from patient records"
                )
            else:
                # External evidence
                evidence = Evidence(
                    patient_id="EXTERNAL_FDA",
                    clinical_note_snippet=doc.get('claim', '')[:200],
                    relevance_score=1.0,
                    claim=f"Retrieved from {ev_source}",
                    source="External" # Custom field if Evidence supports it, otherwise use available fields
                )
                
            evidence_list.append(evidence)
        
        return evidence_list
    
    def research(self, task: str, query: str, top_k: int = 5) -> Dict:
        """
        Execute research task using hybrid retrieval AND external tools.
        """
        print(f"\n{'='*70}")
        print(f"[SEARCH] RESEARCHER AGENT: Executing Research Task")
        print(f"{'='*70}")
        print(f"Task: {task}")
        print(f"Query: {query}")
        
        documents = []
        
        # 1. Internal RAG Search (Always run)
        rag_results = self.retrieve_context(query, top_k=top_k)
        for doc in rag_results:
            doc["source"] = "Internal EHR"
            documents.append(doc)

        # 2. External Tool Check (Deep Research)
        # Check if query mentions medications
        query_lower = query.lower()
        # Common drug classes and names - extend this list
        drug_keywords = [
            "metformin", "lisinopril", "insulin", "aspirin", "warfarin", 
            "simvastatin", "atorvastatin", "drug", "medication", "interaction", 
            "side effect", "contraindication", "dose", "label", "fda"
        ]
        
        should_check_fda = any(kw in query_lower for kw in drug_keywords)
        
        if should_check_fda:
            print(f"   [TOOL] Detected medication query, performing Deep Research (OpenFDA)...")
            
            # Only search for actual drug names, not all words
            # Filter against common non-drug words to reduce false positives
            non_drug_words = {
                "patient", "currently", "concerned", "about", "should",
                "would", "recommend", "treatment", "approach", "present",
                "history", "family", "there", "their", "these", "those",
                "interactions", "interaction", "medication", "medications",
                "effects", "effect", "management", "managing", "daily",
                "years", "diagnosed", "elevated", "levels", "blood",
                "pressure", "sugar", "glucose", "cholesterol", "weight",
                "obese", "obesity"
            }
            potential_drugs = [
                word.strip(".,?!") for word in query_lower.split()
                if len(word) > 4 and word.strip(".,?!") not in non_drug_words
            ]
            
            for word in potential_drugs:
                # Heuristic: check if this word is likely a drug name in our tool
                # Real implementation would call the tool and handle "not found" gracefully
                fda_info = self.tool_rxnorm.search_drug(word)
                
                if "error" not in fda_info:
                    # Validate the FDA result has actual content
                    warning = fda_info.get('boxed_warning', '')
                    interactions = fda_info.get('interactions', '')
                    contraindications = fda_info.get('contraindications', '')
                    
                    has_content = any([
                        warning and warning not in ('N/A', '', 'None'),
                        interactions and interactions not in ('N/A', '', 'None'),
                        contraindications and contraindications not in ('N/A', '', 'None')
                    ])
                    
                    if has_content:
                        print(f"      [OK] Found FDA label for: {word}")
                        
                        # Build clinical note from FDA data for display
                        fda_note_parts = [f"FDA Label for {fda_info['drug_name'].upper()}:"]
                        if warning and warning not in ('N/A', '', 'None'):
                            fda_note_parts.append(f"WARNING: {warning[:300]}")
                        if interactions and interactions not in ('N/A', '', 'None'):
                            fda_note_parts.append(f"INTERACTIONS: {interactions[:300]}")
                        if contraindications and contraindications not in ('N/A', '', 'None'):
                            fda_note_parts.append(f"CONTRAINDICATIONS: {contraindications[:300]}")
                        
                        fda_clinical_note = "\n".join(fda_note_parts)
                        
                        # Create a "Document" from the external tool
                        external_doc = {
                            "patient_id": f"FDA_{fda_info['drug_name'].upper()}",
                            "metadata": {"diagnosis": "Drug Information", "source": "OpenFDA"},
                            "clinical_note": fda_clinical_note,
                            "claim": fda_clinical_note,
                            "source": "OpenFDA API",
                            "rrf_score": 1.0
                        }
                        documents.append(external_doc)
                    else:
                        print(f"      [SKIP] No useful FDA content for: {word}")
        
        # Step 3: Extract facts (from both internal and external docs)
        facts = self.extract_facts(query, documents)
        
        # Step 4: Generate evidence
        evidence = self.generate_evidence(query, documents)
        
        result = {
            "documents": documents,
            "facts": facts,
            "evidence": [e.dict() for e in evidence],
            "num_documents": len(documents),
            "num_facts": len(facts)
        }
        
        print(f"\n[OK] Research complete:")
        print(f"   Internal Docs: {len(rag_results)}")
        print(f"   External Docs: {len(documents) - len(rag_results)}")
        print(f"   Facts extracted: {result['num_facts']}")
        
        return result
    
    def update_state(self, state: AgentState, research_result: Dict) -> AgentState:
        """Update the agent state with research results."""
        state["retrieved_context"] = research_result["documents"]
        state["extracted_facts"] = research_result["facts"]
        state["sources"] = research_result["evidence"]
        state["messages"].append({
            "agent": "researcher",
            "message": f"Retrieved {research_result['num_documents']} documents, extracted {research_result['num_facts']} facts"
        })
        return state


if __name__ == "__main__":
    import os
    
    print("=" * 70)
    print("[SEARCH] RESEARCHER AGENT TEST (WITH DEEP RESEARCH)")
    print("=" * 70)
    
    records_path = "src/data/records/patients.json"
    
    if os.path.exists(records_path):
        researcher = ResearcherAgent(records_path)
        
        # Test drug query
        query = "What are the Black Box Warnings for Metformin?"
        task = "Check for drug warnings"
        
        result = researcher.research(task=task, query=query, top_k=2)
        
    else:
        print(f"\n[WARNING]  Patient records not found at {records_path}")
