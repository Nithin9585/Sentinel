# The Sentinel - System & Data Flow Architecture

## 1. System Architecture (Components)
*How the system is built and how modules connect.*

###  Step 1: User Interface (Input Layer)
**Inputs:** Medical question, Patient symptoms, Clinical summary, Diagnosis query.
**Interface:** Web app / API / Chatbot.
**Example:** "What is the best treatment for diabetes in elderly patients?"

###  Step 2: Query Preprocessing Module
**Goal:** Clean input and make it understandable for AI.
*   Remove unnecessary symbols.
*   Correct grammar.
*   Normalize medical terms.
*   **Detect Query Type:** Diagnosis, Treatment, Drug info, Summary.

###  Step 3: Context Router (The Brain)
**Goal:** Decide between Hybrid RAG or Full Context LLM.
**Criteria:** Query length, Complexity, Medical history need, Temporal info.
*   **Path A: Hybrid RAG** (For factual info).
*   **Path B: Full Context LLM** (For deep reasoning/patient history).

###  Step 4A: Hybrid RAG System (If Path A)
1.  **Sparse Retriever:** Keyword search (BM25) for exact matches.
2.  **Dense Retriever:** Embeddings (Sentence-BERT) for semantic meaning.
3.  **Hybrid Merger:** Combines and ranks results.
4.  **Knowledge Base:** Textbooks, Papers, Guidelines, Drug DBs.

###  Step 4B: Full Context Processor (If Path B)
*   Feeds entire patient history (Labs, Notes, Diagnosis) directly to LLM for deep personalized reasoning.

###  Step 5: Multi-Agent System (Agentic Layer)
**Pattern:** ReAct (Reason → Act → Observe → Repeat).
1.  **[PLAN] Planner Agent:** Organizer. Breaks query into tasks (e.g., "Get symptoms -> Check drugs -> Verify safety").
2.  **[SEARCH] Researcher Agent:** Data Collector. Calls retriever, searches DBs, reads docs.
3.  **[OK] Verifier Agent:** Quality Checker. Runs hallucination detector, checks accuracy.

###  Step 6: Hallucination Detection System (CHECK Module)
**Goal:** Detect if AI is lying/guessing.
*   **Method:** Run multiple models, calculate Probability, Entropy, Variance.
*   **Output:** Safe answer OR Flag "Needs human review".

###  Step 7: Safety & Compliance Layer
*   **Drug Safety:** RxNorm checks (interactions, dosage).
*   **Policy Rules:** No illegal/harmful advice.
*   **Privacy Filter:** PII removal (HIPAA compliance).

###  Step 8: Evidence Attribution Module
*   Attaches source documents, page numbers, and retrieval scores for transparency.

###  Step 9: LLM Generation Engine
*   Generates draft response using Query, Retrieved Docs, Agent Outputs, and Safety Flags.

###  Step 10: Automated Evaluation Module
*   **LLM-as-Judge:** Uses PDSQI-9 rubric (Accuracy, Safety, Clarity).
*   **ICC Calculation:** Compares AI vs Human performance.

###  Step 11: Output Interface
*   Final Answer + Evidence Links + Safety Score + Warnings.

---

## 2. Data Flow Architecture (Information Movement)
*How data travels step-by-step.*

1.  **Input:** User query/Patient info -> Buffer/Encrypted Storage.
2.  **Cleaning:** Normalize, Fix encoding -> JSON format.
3.  **Feature Extraction:** Extract Keywords, Symptoms, Disease Codes -> Vectors.
4.  **Routing Decision:** Features -> Router -> Route Label (RAG/Full).
5.  **Retrieval Flow:**
    *   *RAG:* Embeddings -> Indexes -> Merge -> Top-K Docs.
    *   *Full Context:* Patient DB -> Context Window.
6.  **Agent Exchange:** Tasks (Planner) <-> Facts (Researcher) <-> Validation (Verifier).
7.  **Inference:** Inputs -> LLM -> Probabilities/Tokens.
8.  **Uncertainty:** Probabilities -> CHECK Module -> Entropy/Variance Calculation -> Flags.
9.  **Safety Validation:** Output -> Drug/Rule DB Checks.
10. **Evaluation:** Answer -> Judge -> PDSQI-9 Scores.
11. **Final Output:** Displayed to user & logged.
