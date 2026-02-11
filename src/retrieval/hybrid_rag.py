from typing import List, Dict
from .vector_store import MedicalVectorStore
from .sparse_retrieval import SparseRetriever

class HybridRAG:
    """
    Hybrid Retrieval-Augmented Generation system.
    Combines Dense (Semantic) and Sparse (Keyword) retrieval.
    Step 4A from ARCHITECTURE.md - Hybrid Merger component.
    """
    
    def __init__(self, records_path: str = "src/data/records/patients.json"):
        """
        Initialize both dense and sparse retrievers.
        
        Args:
            records_path: Path to patient records JSON
        """
        print(" Initializing Hybrid RAG System...")
        
        # Initialize dense retriever (ChromaDB + embeddings)
        print("\n[1] Setting up Dense Retriever (Semantic Search)...")
        self.dense_retriever = MedicalVectorStore()
        self.dense_retriever.load_patient_records(records_path)
        
        # Initialize sparse retriever (BM25)
        print("\n[2] Setting up Sparse Retriever (BM25 Keyword Search)...")
        self.sparse_retriever = SparseRetriever()
        self.sparse_retriever.load_patient_records(records_path)
        
        print("\n[OK] Hybrid RAG System ready!")
    
    def reciprocal_rank_fusion(
        self,
        dense_results: List[Dict],
        sparse_results: List[Dict],
        k: int = 60
    ) -> List[Dict]:
        """
        Combine results using Reciprocal Rank Fusion (RRF).
        
        RRF Formula: score(d) = sum(1 / (k + rank_i(d)))
        where rank_i(d) is the rank of document d in result set i
        
        Args:
            dense_results: Results from dense retriever
            sparse_results: Results from sparse retriever
            k: Constant to prevent division by zero (typically 60)
            
        Returns:
            Merged and re-ranked results
        """
        # Create a score dictionary
        rrf_scores = {}
        
        # Process dense results
        for rank, result in enumerate(dense_results, start=1):
            patient_id = result['patient_id']
            score = 1 / (k + rank)
            
            if patient_id not in rrf_scores:
                rrf_scores[patient_id] = {
                    'score': 0,
                    'result': result,
                    'sources': []
                }
            
            rrf_scores[patient_id]['score'] += score
            rrf_scores[patient_id]['sources'].append(f'dense_rank_{rank}')
        
        # Process sparse results
        for rank, result in enumerate(sparse_results, start=1):
            patient_id = result['patient_id']
            score = 1 / (k + rank)
            
            if patient_id not in rrf_scores:
                rrf_scores[patient_id] = {
                    'score': 0,
                    'result': result,
                    'sources': []
                }
            
            rrf_scores[patient_id]['score'] += score
            rrf_scores[patient_id]['sources'].append(f'sparse_rank_{rank}')
        
        # Sort by RRF score
        merged_results = sorted(
            rrf_scores.values(),
            key=lambda x: x['score'],
            reverse=True
        )
        
        # Format output
        formatted_results = []
        for item in merged_results:
            result = item['result'].copy()
            result['rrf_score'] = item['score']
            result['matched_by'] = ', '.join(item['sources'])
            formatted_results.append(result)
        
        return formatted_results
    
    def hybrid_search(
        self,
        query: str,
        top_k: int = 5,
        retrieve_k: int = 10
    ) -> Dict:
        """
        Perform hybrid search combining dense and sparse retrieval.
        
        Args:
            query: The search query
            top_k: Final number of results to return after fusion
            retrieve_k: Number of results to retrieve from each retriever before fusion
            
        Returns:
            Dictionary with merged results
        """
        print(f"\n{'='*60}")
        print(f"[SEARCH] Hybrid Search: '{query}'")
        print(f"{'='*60}")
        
        # Get results from both retrievers
        print("\n[STATS] Retrieving from Dense (Semantic) Search...")
        dense_results = self.dense_retriever.dense_search(query, top_k=retrieve_k)
        
        print("\n[STATS] Retrieving from Sparse (BM25) Search...")
        sparse_results = self.sparse_retriever.sparse_search(query, top_k=retrieve_k)
        
        # Merge using RRF
        print("\n Merging results with Reciprocal Rank Fusion...")
        merged_results = self.reciprocal_rank_fusion(
            dense_results['results'],
            sparse_results['results']
        )
        
        # Return top-k
        final_results = merged_results[:top_k]
        
        return {
            "query": query,
            "num_dense_results": dense_results['num_results'],
            "num_sparse_results": sparse_results['num_results'],
            "num_final_results": len(final_results),
            "results": final_results
        }
    
    def retrieve_context(self, query: str, top_k: int = 3) -> str:
        """
        Retrieve relevant context as formatted text for LLM input.
        
        Args:
            query: The search query
            top_k: Number of results to include
            
        Returns:
            Formatted context string
        """
        results = self.hybrid_search(query, top_k=top_k)
        
        context_parts = [f"Query: {query}\n"]
        context_parts.append(f"Retrieved {results['num_final_results']} relevant patient records:\n")
        
        for i, result in enumerate(results['results'], 1):
            context_parts.append(f"\n--- Patient Record {i} ---")
            context_parts.append(f"Patient ID: {result['patient_id']}")
            context_parts.append(f"Diagnosis: {result['metadata']['diagnosis']}")
            context_parts.append(f"Age: {result['metadata']['age']}, Gender: {result['metadata']['gender']}")
            context_parts.append(f"Relevance Score: {result['rrf_score']:.4f}")
            context_parts.append(f"Matched by: {result['matched_by']}")
            context_parts.append(f"\nClinical Note:\n{result['clinical_note']}\n")
        
        return "\n".join(context_parts)


# Example usage and testing
if __name__ == "__main__":
    import os
    
    print("=" * 60)
    print("[MEDICAL] Hybrid RAG System Test")
    print("=" * 60)
    
    records_path = "src/data/records/patients.json"
    
    if os.path.exists(records_path):
        # Initialize hybrid RAG
        hybrid_rag = HybridRAG(records_path)
        
        # Test queries
        print("\n" + "=" * 60)
        print("[TEST] Testing Hybrid Search")
        print("=" * 60)
        
        test_queries = [
            "Patient with diabetes and high blood sugar levels",
            "Elderly patient with hypertension treatment",
            "Drug recommendations for heart disease"
        ]
        
        for query in test_queries:
            results = hybrid_rag.hybrid_search(query, top_k=3)
            
            print(f"\n\n{'='*60}")
            print(f"Results for: {query}")
            print(f"{'='*60}")
            print(f"Dense results: {results['num_dense_results']}")
            print(f"Sparse results: {results['num_sparse_results']}")
            print(f"Final merged results: {results['num_final_results']}")
            
            for i, result in enumerate(results['results'], 1):
                print(f"\n   Result {i}:")
                print(f"     Patient ID: {result['patient_id'][:12]}...")
                print(f"     Diagnosis: {result['metadata']['diagnosis']}")
                print(f"     RRF Score: {result['rrf_score']:.4f}")
                print(f"     Matched by: {result['matched_by']}")
                print(f"     Clinical Note: {result['clinical_note'][:150]}...")
        
        # Test context retrieval
        print("\n\n" + "=" * 60)
        print("[INFO] Testing Context Retrieval for LLM")
        print("=" * 60)
        
        context = hybrid_rag.retrieve_context(
            "What treatment is recommended for elderly patients with diabetes?",
            top_k=2
        )
        print(context)
        
    else:
        print(f"\n[WARNING]  Patient records not found at {records_path}")
        print("Please run 'python src/data/generation.py' first to generate synthetic data.")
