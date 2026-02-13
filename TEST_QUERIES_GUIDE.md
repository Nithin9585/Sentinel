# 🛡️ SENTINEL - Test Queries & Frontend Usage Guide

## How to Use the Frontend

1. **Open Streamlit**: http://localhost:8501
2. **Enter Query** in the text area
3. **Click "Submit Query"** button
4. **View Results** in multiple tabs (Answer, Evidence, Safety, Metrics, Debug)

---

## 📋 Test Queries (Real Doctor Scenarios)

### **CATEGORY 1: HYPERTENSION MANAGEMENT**

#### Query 1 (Simple Hypertension)
```
What is the recommended treatment approach for a 45-year-old male patient 
with newly diagnosed hypertension (BP 140/90) and elevated cholesterol?
```
**Expected Topics**: ACE inhibitors, statins, lifestyle modifications, sodium reduction

---

#### Query 2 (Complex - Multiple Comorbidities)
```
I have a 62-year-old male patient with hypertension (140/90), 
type 2 diabetes (HbA1c 8.5%), and elevated triglycerides (250 mg/dL). 
What medication adjustments would you recommend?
```
**Expected Topics**: Metformin optimization, ACE inhibitors, statin therapy, lifestyle changes

---

### **CATEGORY 2: DIABETES MANAGEMENT**

#### Query 3 (Poorly Controlled Diabetes)
```
How should I manage a 45-year-old patient with type 2 diabetes 
whose HbA1c is 7.5% despite being on Metformin 1000mg daily?
```
**Expected Topics**: Medication escalation, SGLT2 inhibitors, insulin consideration, lifestyle review

---

#### Query 4 (Type 2 Diabetes with Complications)
```
My patient is a 67-year-old male with obesity (BMI 34.5), 
type 2 diabetes (glucose 200 mg/dL), hypertension, and high LDL (160 mg/dL). 
What is my treatment strategy?
```
**Expected Topics**: Intensive glucose control, cardiovascular risk reduction, statin therapy, weight management

---

### **CATEGORY 3: CARDIOVASCULAR RISK**

#### Query 5 (Drug Interactions Check)
```
A 52-year-old patient is currently on Lisinopril, Atorvastatin, 
and Metformin. Are there any drug interactions I should be concerned about?
```
**Expected Topics**: Drug safety, interaction profile, monitoring parameters

---

#### Query 6 (Preventive Care)
```
What preventive measures should I recommend for a 45-year-old male 
with a family history of heart disease, hypertension, 
and elevated cholesterol total 240 mg/dL?
```
**Expected Topics**: Aspirin therapy, aggressive lipid management, lifestyle modifications, screening

---

### **CATEGORY 4: MEDICATION MANAGEMENT**

#### Query 7 (Side Effects & Tolerability)
```
My patient reports persistent cough after starting Lisinopril. 
What are the alternatives for hypertension management with good tolerability?
```
**Expected Topics**: ACE inhibitor cough, ARB alternatives, beta-blockers, calcium channel blockers

---

#### Query 8 (Dosage Optimization)
```
A 45-year-old patient with hypertension is on Amlodipine 5mg daily 
but BP remains 140/90. Should I increase the dose or add another agent?
```
**Expected Topics**: Dose escalation, combination therapy, medication timing, adherence assessment

---

### **CATEGORY 5: COMPLEX CLINICAL SCENARIOS**

#### Query 9 (Multi-System Disease)
```
I have a 58-year-old female patient with:
- Hypertension (BP 140/90)
- Type 2 Diabetes (HbA1c 7.5%, glucose 180)
- Dyslipidemia (TC 220, LDL 130, HDL 50)
- Former smoker with family history of heart disease
- Currently on Lisinopril and Metformin

What treatment modifications would optimize her cardiovascular risk reduction?
```
**Expected Topics**: Triple therapy, statin intensification, blood pressure targets, diabetes optimization, smoking counseling

---

#### Query 10 (Elderly Patient Management)
```
My 67-year-old male patient has multiple comorbidities and polypharmacy concerns. 
His current regimen includes Atorvastatin, Metformin, Lisinopril, and Aspirin. 
His blood glucose is 200 mg/dL and HbA1c 8.5%. How should I approach optimization 
while minimizing medication burden and adverse effects?
```
**Expected Topics**: Deprescribing, goal-directed therapy, medication reconciliation, fall risk

---

### **CATEGORY 6: RECENT SYMPTOM QUERIES**

#### Query 11 (Acute Presentation)
```
A 45-year-old male patient with hypertension and diabetes presents with 
new onset chest pain and shortness of breath. What is my immediate management?
```
**Expected Topics**: Acute coronary syndrome, risk stratification, urgent investigation, emergency referral

---

#### Query 12 (Lifestyle Counseling)
```
What dietary and lifestyle modifications should I recommend for patients 
with both hypertension and elevated cholesterol similar to a 42-year-old 
male with BP 140/90 and cholesterol 220?
```
**Expected Topics**: DASH diet, sodium restriction, weight loss, exercise, Mediterranean diet

---

## 🔍 HOW THE SYSTEM WILL RESPOND

For each query, the Sentinel frontend will show:

### **📝 ANSWER TAB**
Evidence-based clinical recommendation with:
- Detailed treatment rationale
- Evidence-based justification
- PDSQI-9 quality score

### **🔗 EVIDENCE TAB**
Retrieved patient records supporting the answer:
- Relevant clinical notes
- Lab values referenced
- Similarity scores

### **✅ SAFETY TAB**
- ✅ Hallucination detection status
- 🟢 Confidence level (High/Medium/Low)
- ⚠️ Drug interaction alerts
- 🔐 PII removal confirmation

### **📈 METRICS TAB**
- Confidence score (%)
- Verification status
- Route used (Hybrid RAG vs Full Context)
- Complexity score

### **🔬 DEBUG TAB**
- Execution path through the multi-agent system
- Number of documents retrieved
- Processing trace

---

## 💡 TIPS FOR BEST RESULTS

### **Good Query Structure:**
```
"I have a [AGE]-year-old [GENDER] patient with [CONDITIONS].
Current medications: [DRUGS]. Lab values: [KEY VALUES].
What is the recommended [ACTION/TREATMENT]?"
```

### **Example of Well-Structured Query:**
```
"I have a 45-year-old male with hypertension (BP 140/90), 
type 2 diabetes (HbA1c 7.5%), and dyslipidemia (LDL 160). 
Currently on Metformin and Lisinopril. What medication adjustments 
would optimize his cardiovascular risk?"
```

---

## 🎯 WHAT THE SYSTEM WILL TEST

| Component | What Gets Tested | Example Query |
|-----------|-----------------|---|
| **Retrieval** | Can it find relevant patient records? | "Hypertension treatment in elderly" |
| **Reasoning** | Can it synthesize multiple factors? | "Multiple comorbidities + drug interactions" |
| **Safety** | Does it catch risky recommendations? | "Drug with contraindication" |
| **Verification** | Does it validate against evidence? | "Treatment guideline adherence" |
| **Accuracy** | Does it give correct evidence? | "Specific lab value interpretation" |

---

## 🚨 TEST ERROR CASES (These should be handled gracefully)

### Query 1: Insufficient Data
```
"What treatment for a patient?"  
→ System should ask for more details
```

### Query 2: Hallucination Risk
```
"Is drug X safe with medication Y when Z is present?"
→ Should verify against safety database  
```

### Query 3: PII Presence
```
"My patient John Smith, DOB 01/15/1980, ID #12345 has..."
→ Should remove PII before processing
```

---

## 📊 EXPECTED SYSTEM BEHAVIOR

**All queries should follow this flow:**

```
1. PREPROCESSING
   ↓
2. ROUTING DECISION (Hybrid RAG vs Full Context)
   ↓
3. PARALLEL EXECUTION
   ├─ Research Agent (Retrieve records)
   └─ Temporal Agent (Analyze trends)
   ↓
4. VERIFICATION
   ├─ Fact checking
   ├─ Safety validation
   └─ Hallucination detection
   ↓
5. QUALITY AUDIT (PDSQI-9 scoring)
   ↓
6. FINAL ANSWER + EVIDENCE + SAFETY SCORE
```

---

## 🎓 LEARNING QUERIES

Try these to understand system capabilities:

1. **Simple Lookup**: "What are the side effects of Metformin?"
2. **Comparative**: "ACE inhibitors vs ARBs for hypertension - which first line?"
3. **Guidelines**: "What are the JNC-8 guidelines for hypertension targets?"
4. **Drug Info**: "Interactions between Lisinopril and NSAIDs?"
5. **Risk Assessment**: "Cardiovascular risk calculation for this patient profile?"

---

## 📌 EXAMPLE WORKFLOW

### **You Type:**
```
"I have a 45-year-old male with hypertension (BP 140/90) 
and cholesterol 240. What medications would you recommend?"
```

### **System Does:**
1. ✅ Cleans your query
2. ✅ Identifies query type: "medication recommendation"
3. ✅ Routes to: Hybrid RAG (factual + simple)
4. ✅ Retrieves 5 similar patient cases
5. ✅ Extracts 8 facts from retrieved records
6. ✅ Verifies facts against sources
7. ✅ Generates answer based on verified facts
8. ✅ Scores answer with PDSQI-9 rubric
9. ✅ Checks for hallucinations, drug safety, PII
10. ✅ Returns: Answer + Evidence + Safety Score

### **You See (in Tabs):**
- **Answer**: "Recommended medications are ACE inhibitor + Statin..."
- **Evidence**: 3 source documents with relevant patient cases
- **Safety**: ✅ High confidence, ✅ No hallucinations, ✅ Drug interactions checked
- **Metrics**: 85/100 Quality Score, Route: Hybrid RAG, Complexity: 6/10
- **Debug**: Full execution trace

---

## ⚡ QUICK START TEST

**Fastest 3-Query Test Sequence:**

### Query 1 (Warm-up):
```
"How do I manage hypertension in a 50-year-old patient?"
```

### Query 2 (Moderate):
```
"A 45-year-old with hypertension, diabetes, and high cholesterol is 
on Metformin and Lisinopril. His HbA1c is 7.5% and LDL is 160. 
What medication adjustments would you recommend?"
```

### Query 3 (Complex):
```
"I have a 62-year-old male with hypertension (140/90), diabetes 
(HbA1c 8.5%), dyslipidemia, obesity (BMI 34.5), and family history of 
early heart disease. He's on Metformin, Lisinopril, and Atorvastatin. 
His glucose is 200 md/dL and triglycerides are 250. How would you 
optimize his treatment to reduce cardiovascular risk?"
```

---

**🎬 You're Ready to Test!**

Open http://localhost:8501 and copy-paste any query above into the Streamlit app.

