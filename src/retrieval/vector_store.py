import chromadb
from sentence_transformers import SentenceTransformer
import json
import os
from typing import List, Dict, Optional

class MedicalVectorStore:
    """
    Dense retrieval system using ChromaDB and sentence embeddings.
    Step 4A from ARCHITECTURE.md - Dense Retriever component.
    """
    
    def __init__(
        self, 
        collection_name: str = "medical_records",
        db_path: str = "./chroma_db",
        model_name: str = 'all-MiniLM-L6-v2'
    ):
        """
        Initialize the vector database.
        
        Args:
            collection_name: Name of the ChromaDB collection
            db_path: Path to store the database
            model_name: Sentence transformer model for embeddings
        """
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path=db_path)
        
        # Get or create collection
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"description": "Medical patient records with clinical notes"}
        )
        
        # Load sentence transformer for embeddings
        print(f" Loading embedding model: {model_name}")
        self.encoder = SentenceTransformer(model_name)
        print("Model loaded successfully")
    
    def load_patient_records(self, records_path: str = "src/data/records/patients.json"):
        """
        Load patient records and create embeddings from clinical notes.
        
        Args:
            records_path: Path to the JSON file with patient records
        """
        if not os.path.exists(records_path):
            raise FileNotFoundError(f"Patient records not found at {records_path}")
        
        print(f" Loading patient records from {records_path}")
        with open(records_path, 'r') as f:
            patients = json.load(f)
        
        print(f" Processing {len(patients)} patient records...")
        
        # Prepare batch data
        ids = []
        documents = []
        embeddings = []
        metadatas = []
        
        for i, patient in enumerate(patients):
            # Extract clinical note (main text for RAG)
            clinical_note = patient.get('clinical_note', '')
            
            if not clinical_note:
                print(f"  Patient {patient.get('id', 'unknown')} has no clinical note, skipping...")
                continue
            
            # Generate embedding
            embedding = self.encoder.encode(clinical_note).tolist()
            
            # Prepare metadata for filtering/context
            metadata = {
                "patient_id": patient.get('id', f'patient_{i}'),
                "age": patient.get('demographics', {}).get('age', 'unknown'),
                "gender": patient.get('demographics', {}).get('gender', 'unknown'),
                "diagnosis": patient.get('targets', {}).get('diagnosis', 'unknown')
            }
            
            ids.append(patient['id'])
            documents.append(clinical_note)
            embeddings.append(embedding)
            metadatas.append(metadata)
            
            if (i + 1) % 10 == 0:
                print(f"  Processed {i + 1}/{len(patients)} records...")
        
        # Add to ChromaDB in batch
        print(f"Storing {len(ids)} records in vector database...")
        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
        
        print(f"[OK] Successfully loaded {len(ids)} patient records into vector store")
    
    def dense_search(
        self, 
        query: str, 
        top_k: int = 5,
        filter_metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Perform semantic search using dense embeddings.
        
        Args:
            query: The search query
            top_k: Number of results to return
            filter_metadata: Optional metadata filters (e.g., {"gender": "Female"})
            
        Returns:
            Dictionary with search results including documents, distances, and metadata
        """
        print(f" Searching for: '{query}'")
        
        # Generate query embedding
        query_embedding = self.encoder.encode(query).tolist()
        
        # Perform vector search
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
            where=filter_metadata  # Optional filtering
        )
        
        # Format results
        formatted_results = {
            "query": query,
            "num_results": len(results['ids'][0]) if results['ids'] else 0,
            "results": []
        }
        
        if results['ids']:
            for i in range(len(results['ids'][0])):
                formatted_results["results"].append({
                    "patient_id": results['ids'][0][i],
                    "clinical_note": results['documents'][0][i],
                    "distance": results['distances'][0][i],
                    "metadata": results['metadatas'][0][i]
                })
        
        return formatted_results
    
    def get_collection_stats(self) -> Dict:
        """Get statistics about the vector store."""
        count = self.collection.count()
        return {
            "total_records": count,
            "collection_name": self.collection.name
        }
    
    def clear_collection(self):
        """Delete all records from the collection."""
        self.client.delete_collection(name=self.collection.name)
        print(f"  Cleared collection: {self.collection.name}")


# Example usage and testing
if __name__ == "__main__":
    print("=" * 60)
    print(" Medical Vector Store Test")
    print("=" * 60)
    
    # Initialize vector store
    vector_store = MedicalVectorStore()
    
    # Check if records exist
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        # Load patient records
        vector_store.load_patient_records(records_path)
        
        # Get stats
        stats = vector_store.get_collection_stats()
        print(f"\n Vector Store Stats:")
        print(f"   Total records: {stats['total_records']}")
        
        # Test search
        print("\n" + "=" * 60)
        print("[SEARCH] Testing Dense Search")
        print("=" * 60)
        
        test_queries = [
            "Patient with diabetes and high blood sugar",
            "Elderly patient with heart disease",
            "Treatment for hypertension"
        ]
        
        for query in test_queries:
            results = vector_store.dense_search(query, top_k=3)
            print(f"\nQuery: {query}")
            print(f"Found {results['num_results']} results:")
            
            for i, result in enumerate(results['results'], 1):
                print(f"\n  Result {i}:")
                print(f"    Patient ID: {result['patient_id']}")
                print(f"    Diagnosis: {result['metadata']['diagnosis']}")
                print(f"    Distance Score: {result['distance']:.4f}")
                print(f"    Clinical Note Preview: {result['clinical_note'][:150]}...")
    else:
        print(f"\n[WARNING]  Patient records not found at {records_path}")
        print("Please run 'python src/data/generation.py' first to generate synthetic data.")
