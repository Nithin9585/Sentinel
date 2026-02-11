from rank_bm25 import BM25Okapi
import json
import os
from typing import List, Dict
import re

class SparseRetriever:
    """
    BM25-based sparse retrieval for keyword matching.
    Step 4A from ARCHITECTURE.md - Sparse Retriever component.
    """
    
    def __init__(self):
        """Initialize the BM25 retriever."""
        self.bm25 = None
        self.documents = []
        self.patient_ids = []
        self.metadatas = []
    
    def tokenize(self, text: str) -> List[str]:
        """
        Simple tokenization for medical text.
        
        Args:
            text: Text to tokenize
            
        Returns:
            List of tokens (words)
        """
        # Convert to lowercase and split on non-alphanumeric
        text = text.lower()
        tokens = re.findall(r'\b\w+\b', text)
        return tokens
    
    def load_patient_records(self, records_path: str = "src/data/records/patients.json"):
        """
        Load patient records for BM25 indexing.
        
        Args:
            records_path: Path to the patient records JSON file
        """
        if not os.path.exists(records_path):
            raise FileNotFoundError(f"Patient records not found at {records_path}")
        
        print(f" Loading patient records from {records_path}")
        with open(records_path, 'r') as f:
            patients = json.load(f)
        
        print(f" Indexing {len(patients)} patient records for BM25...")
        
        # Extract documents and metadata
        corpus = []
        for patient in patients:
            clinical_note = patient.get('clinical_note', '')
            if not clinical_note:
                continue
            
            # Tokenize and store
            tokens = self.tokenize(clinical_note)
            corpus.append(tokens)
            
            # Store document and metadata
            self.documents.append(clinical_note)
            self.patient_ids.append(patient['id'])
            self.metadatas.append({
                "patient_id": patient['id'],
                "age": patient.get('demographics', {}).get('age', 'unknown'),
                "gender": patient.get('demographics', {}).get('gender', 'unknown'),
                "diagnosis": patient.get('targets', {}).get('diagnosis', 'unknown')
            })
        
        # Build BM25 index
        self.bm25 = BM25Okapi(corpus)
        print(f"[OK] BM25 index created with {len(self.documents)} documents")
    
    def sparse_search(self, query: str, top_k: int = 5) -> Dict:
        """
        Perform BM25 keyword search.
        
        Args:
            query: The search query
            top_k: Number of results to return
            
        Returns:
            Dictionary with search results
        """
        if self.bm25 is None:
            raise ValueError("BM25 index not loaded. Call load_patient_records() first.")
        
        print(f"[SEARCH] BM25 Search for: '{query}'")
        
        # Tokenize query
        query_tokens = self.tokenize(query)
        
        # Get BM25 scores
        scores = self.bm25.get_scores(query_tokens)
        
        # Get top-k indices
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        
        # Format results
        results = {
            "query": query,
            "num_results": min(top_k, len(top_indices)),
            "results": []
        }
        
        for idx in top_indices:
            if scores[idx] > 0:  # Only include results with positive scores
                results["results"].append({
                    "patient_id": self.patient_ids[idx],
                    "clinical_note": self.documents[idx],
                    "bm25_score": float(scores[idx]),
                    "metadata": self.metadatas[idx]
                })
        
        return results
    
    def get_stats(self) -> Dict:
        """Get statistics about the indexed corpus."""
        return {
            "total_documents": len(self.documents),
            "indexed": self.bm25 is not None
        }


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print(" Sparse Retrieval (BM25) Test")
    print("=" * 60)
    
    # Initialize retriever
    retriever = SparseRetriever()
    
    # Check if records exist
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        # Load and index patient records
        retriever.load_patient_records(records_path)
        
        # Get stats
        stats = retriever.get_stats()
        print(f"\n[STATS] BM25 Index Stats:")
        print(f"   Total documents: {stats['total_documents']}")
        print(f"   Indexed: {stats['indexed']}")
        
        # Test searches
        print("\n" + "=" * 60)
        print("[SEARCH] Testing BM25 Search")
        print("=" * 60)
        
        test_queries = [
            "diabetes high glucose",
            "hypertension blood pressure medication",
            "elderly heart disease treatment",
            "cholesterol triglycerides HDL LDL"
        ]
        
        for query in test_queries:
            results = retriever.sparse_search(query, top_k=3)
            print(f"\nQuery: {query}")
            print(f"Found {results['num_results']} results:")
            
            for i, result in enumerate(results['results'], 1):
                print(f"\n  Result {i}:")
                print(f"    Patient ID: {result['patient_id'][:8]}...")
                print(f"    Diagnosis: {result['metadata']['diagnosis']}")
                print(f"    BM25 Score: {result['bm25_score']:.4f}")
                print(f"    Clinical Note Preview: {result['clinical_note'][:120]}...")
    else:
        print(f"\n[WARNING]  Patient records not found at {records_path}")
        print("Please run 'python src/data/generation.py' first to generate synthetic data.")
