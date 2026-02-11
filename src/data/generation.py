from openai import OpenAI
import os
import json
import uuid
from dotenv import load_dotenv
from schema import PatientRecord

load_dotenv()

SYSTEM_PROMPT = """
You are a medical synthetic data generator.

Rules:
- Generate fully FAKE patient data.
- Values must be medically realistic and internally consistent.
- Lab values must match conditions.
  Example:
  - Diabetes → high HbA1c & glucose
  - Hypertension → high BP
  - High cholesterol → LDL elevated
- clinical_note must read like a real doctor's note.
- treatment_plan and drug_recommendations must match diagnosis.
- Return ONLY valid JSON matching the PatientRecord schema.
"""

client = OpenAI(
    api_key=os.getenv("groq_api_key"),
    base_url="https://api.groq.com/openai/v1",
)

def generate_data():
    """Generate a single synthetic patient record."""
    
    try:
        # Create the JSON schema description for the prompt
        schema_description = PatientRecord.model_json_schema()
        
        res = client.chat.completions.create(
            model="llama-3.1-8b-instant",  # Faster, uses fewer tokens
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": f"Generate one fake patient record matching this schema:\n{json.dumps(schema_description, indent=2)}"}
            ],
            response_format={"type": "json_object"},
            temperature=0.8
        )
        
        # Parse the JSON response
        raw_json = res.choices[0].message.content
        patient_data = json.loads(raw_json)
        
        # Validate with Pydantic
        patient = PatientRecord(**patient_data)
        
        # Ensure unique ID
        patient.id = str(uuid.uuid4())
        
        return patient.model_dump()
    
    except Exception as e:
        if "rate_limit_exceeded" in str(e):
            print(f"Rate limit reached! Please wait or switch to a smaller model.")
            print(f"Error: {e}")
        else:
            print(f"Error generating data: {e}")
        raise

def generate_dataset(num_records: int):
    """Generate a list of synthetic patient records."""
    return [generate_data() for _ in range(num_records)]

def save_json(data, filename="patients.json"):
    """Save dataset to JSON file in records directory."""
    records_dir = "records"
    os.makedirs(records_dir, exist_ok=True)
    
    filepath = os.path.join(records_dir, filename)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=4)
    print(f" Saved {len(data)} records to {filepath}")

if __name__ == "__main__":
    print(" Generating synthetic medical data...")
    dataset = generate_dataset(100)
    save_json(dataset)
    print(f"Generated {len(dataset)} patient records")
