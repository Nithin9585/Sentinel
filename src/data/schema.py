from pydantic import BaseModel, Field
from typing import List, Optional

# --- Component Models ---

class Demographics(BaseModel):
    age: int = Field(..., description="Age in years")
    gender: str = Field(..., description="Male, Female, or Other")
    ethnicity: str

class ClinicalHistory(BaseModel):
    hypertension: bool = Field(..., description="Does the patient have hypertension?")
    heart_disease: bool
    diabetes: bool
    smoking_status: str = Field(..., description="Never, Former, or Current")
    alcohol_consumption: str
    drug_use: str = Field(..., description="History of recreational drug use")
    family_history: str = Field(..., description="Relevant family medical history")
    allergies: List[str] = Field(default_factory=list, description="List of known allergies")
    current_medications: List[str] = Field(default_factory=list, description="List of active medications")

class LabResults(BaseModel):
    bmi: float = Field(..., description="Body Mass Index")
    blood_pressure: str = Field(..., description="Format: '120/80'")
    cholesterol_total: Optional[int] = Field(None, description="Total Cholesterol in mg/dL")
    triglycerides: Optional[int] = None
    hdl: Optional[int] = None
    ldl: Optional[int] = None
    hba1c: Optional[float] = Field(None, description="HbA1c percentage")
    glucose: Optional[int] = Field(None, description="Fasting Glucose mg/dL")
    insulin: Optional[float] = None
    c_peptide: Optional[float] = None

class TargetVariables(BaseModel):
    """The 'Ground Truth' labels for the AI to predict or learn from."""
    diagnosis: str
    treatment_plan: str
    drug_recommendations: List[str]
    summary: str

# --- Main Record Schema ---

class PatientRecord(BaseModel):
    """
    The complete synthetic patient record used by SynLLM.
    Combines structured data for analysis and unstructured text for RAG.
    """
    id: str = Field(..., description="Unique UUID for the patient")
    demographics: Demographics
    clinical_history: ClinicalHistory
    lab_results: LabResults
    
    # Detailed narrative crucial for RAG retrieval
    clinical_note: str = Field(..., description="A realistic, unstructured doctor's note summarizing the encounter.")
    
    # Ground truth for evaluation
    targets: TargetVariables