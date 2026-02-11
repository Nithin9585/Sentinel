import re
from typing import Literal

QueryType = Literal["diagnosis", "treatment", "drug_info", "summary"]

class QueryPreprocessor:
    """
    Cleans and prepares medical queries for the RAG system.
    Step 2 from ARCHITECTURE.md
    """
    
    # Common medical abbreviations to expand
    MEDICAL_TERMS = {
        "bp": "blood pressure",
        "hr": "heart rate",
        "dm": "diabetes mellitus",
        "htn": "hypertension",
        "cad": "coronary artery disease",
        "copd": "chronic obstructive pulmonary disease",
        "chf": "congestive heart failure",
        "mi": "myocardial infarction",
        "afib": "atrial fibrillation",
        "hba1c": "hemoglobin A1c"
    }
    
    def clean_query(self, query: str) -> str:
        """
        Remove unnecessary symbols and normalize text.
        
        Args:
            query: Raw user input
            
        Returns:
            Cleaned query string
        """
        # Convert to lowercase
        query = query.lower().strip()
        
        # Remove special characters but keep medical symbols like /
        query = re.sub(r'[^\w\s/.-]', '', query)
        
        # Remove extra whitespace
        query = ' '.join(query.split())
        
        return query
    
    def normalize_medical_terms(self, query: str) -> str:
        """
        Expand common medical abbreviations.
        
        Args:
            query: Cleaned query
            
        Returns:
            Query with expanded medical terms
        """
        words = query.split()
        normalized_words = []
        
        for word in words:
            # Check if word is a known abbreviation
            if word in self.MEDICAL_TERMS:
                normalized_words.append(self.MEDICAL_TERMS[word])
            else:
                normalized_words.append(word)
        
        return ' '.join(normalized_words)
    
    def classify_query_type(self, query: str) -> QueryType:
        """
        Detect the type of medical query.
        
        Query Types:
        - diagnosis: Asking about conditions/diseases
        - treatment: Asking about treatment plans
        - drug_info: Asking about medications
        - summary: Asking for patient summaries
        
        Args:
            query: Preprocessed query
            
        Returns:
            QueryType classification
        """
        query_lower = query.lower()
        
        # Diagnosis keywords
        if any(word in query_lower for word in [
            "diagnose", "diagnosis", "condition", "disease", "symptom", 
            "what is", "identify", "detect"
        ]):
            return "diagnosis"
        
        # Treatment keywords
        elif any(word in query_lower for word in [
            "treatment", "treat", "therapy", "manage", "cure", 
            "intervention", "procedure"
        ]):
            return "treatment"
        
        # Drug/medication keywords
        elif any(word in query_lower for word in [
            "drug", "medication", "medicine", "prescription", "dosage",
            "interaction", "side effect", "contraindication"
        ]):
            return "drug_info"
        
        # Summary keywords
        elif any(word in query_lower for word in [
            "summary", "overview", "history", "profile", "record"
        ]):
            return "summary"
        
        # Default to diagnosis if unclear
        return "diagnosis"
    
    def preprocess(self, query: str) -> dict:
        """
        Full preprocessing pipeline.
        
        Args:
            query: Raw user query
            
        Returns:
            Dictionary with cleaned query, normalized query, and type
        """
        cleaned = self.clean_query(query)
        normalized = self.normalize_medical_terms(cleaned)
        query_type = self.classify_query_type(normalized)
        
        return {
            "original": query,
            "cleaned": cleaned,
            "normalized": normalized,
            "type": query_type
        }


# Example usage
if __name__ == "__main__":
    preprocessor = QueryPreprocessor()
    
    # Test queries
    test_queries = [
        "What's the best treatment for DM in elderly patients?",
        "Patient with HTN and high BP - what medication?",
        "Diagnose patient with chest pain and elevated MI markers",
        "Give me a summary of patient history"
    ]
    
    print("[SEARCH] Query Preprocessing Test\n")
    for query in test_queries:
        result = preprocessor.preprocess(query)
        print(f"Original:   {result['original']}")
        print(f"Cleaned:    {result['cleaned']}")
        print(f"Normalized: {result['normalized']}")
        print(f"Type:       {result['type']}")
        print("-" * 60)
