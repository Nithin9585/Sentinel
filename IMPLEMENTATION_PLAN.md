# The Sentinel - Implementation Plan

## Project Overview
**Title:** The Sentinel: A Self-Correcting Multi-Agent Framework for Trustworthy Clinical Decision Support
**Goal:** Build a medical AI system that reduces hallucinations and improves reasoning on Electronic Health Records (EHRs) using multi-agent systems, hybrid RAG, and statistical verification.

---

##  Where to Start? (Immediate Next Steps)

1.  **Environment Setup**: Initialize a Python project with necessary dependencies (LangChain/LangGraph, HuggingFace, Vector DB).
2.  **Data Preparation**: Since real medical data is private, start by generating **Synthetic Data** using the SynLLM approach mentioned in the paper.
3.  **Basic RAG**: Implement a simple RAG pipeline to get the "retrieval" part working before adding the complex agents.

---

##  Detailed Roadmap (From Scratch to Finish)

### Phase 1: Project Setup & Foundation
**Goal:** Establish the codebase structure and development environment.
- [ ] **Initialize Repository**: Set up Git, `.gitignore` (python), and virtual environment.
- [ ] **Dependency Management**: Create `requirements.txt`. Key libraries:  `langgraph`, `pydantic`, `sentence-transformers`, `chromadb` or `faiss`, `torch`, `transformers`, `openai` (or open source alternative).
- [ ] **Directory Structure**:
    ```text
    /src
      /agents       # Agent definitions (Planner, Reasoner, etc.)
      /data         # Synthetic data generation & storage
      /retrieval    # Hybrid RAG & Vector DB logic
      /sentinel     # Hallucination detection engine (CHECK framework)
      /evaluation   # LLM-as-a-judge scripts
      /utils        # Helpers
    /notebooks      # For experimentation
    main.py         # Entry point
    ```

### Phase 2: Synthetic Data Generation (SynLLM)
**Goal:** Create privacy-preserving clinical records for testing.
- [ ] **Define Schema**: Create a JSON schema for patient records (History, Vitals, Labs, Notes).
- [ ] **Prompt Engineering**: Create prompts (SEEDEX/CLINRULE style) to generate synthetic EHR notes using a high-quality LLM (e.g., GPT-4o or Llama 3).
- [ ] **Generation Script**: Write a script to generate 50-100 synthetic patient cases.
- [ ] **Validation**: Manually or automatically check a few samples for structure.

### Phase 3: Context Router & Hybrid RAG (Steps 2-4)
**Goal:** Build the "Query Preprocessing" and "Context Router" modules.
- [ ] **Preprocessing**: unexpected symbols removal, grammar correction, medical term normalization.
- [ ] **Query Classifier**: Detect if query is Diagnosis, Treatment, Drug info, or Summary.
- [ ] **Vector Database**: Set up ChromaDB or Qdrant for **Dense Retrieval**.
- [ ] **BM25 Search**: Implement **Sparse Retrieval** for keywords.
- [ ] **Hybrid Merger**: Combine results (Reciprocal Rank Fusion).
- [ ] **Context Router**: Logic to route between *Path A (Hybrid RAG)* and *Path B (Full Context)* based on query complexity.

### Phase 4: Multi-Agent System (Step 5)
**Goal:** Implement the "Autonomous Multi-Agent Workflow" using LangGraph.
- [ ] **State Definition**: Define shared state (Question, Plan, Docs, Draft, SafetyFlags).
- [ ] **[PLAN] Planner Agent**: Breaks query into tasks (e.g., "Get symptoms -> Check drugs").
- [ ] **[SEARCH] Researcher Agent**: Executes Hybrid Search, reads docs, extracts facts.
- [ ] **[OK] Verifier Agent**: Checks correctness, runs hallucination detector.
- [ ] **Orchestrator**: Manage the ReAct loop (Reason → Act → Observe).

### Phase 5: Hallucination Detection & Safety (Steps 6-8)
**Goal:** Implement the "CHECK Module" and "Safety Layer".
- [ ] **CHECK Module**: Calculate Token Entropy and Variance to detect uncertainty.
- [ ] **Safety Layer**: Integrate RxNorm for drug interactions.
- [ ] **Privacy Filter**: Remove PII from outputs.
- [ ] **Evidence Attribution**: Attach source docs and page numbers to the final answer.

### Phase 6: Automated Evaluation (LLM-as-a-Judge)
**Goal:** Validate the system using PDSQI-9 rubric.
- [ ] **Rubric Implementation**: Digitize the PDSQI-9 rubric into a system prompt.
- [ ] **Judge Agent**: Create an LLM agent that takes the (Question, Context, Generated Answer) and grades it.
- [ ] **Eval Pipeline**: Run the system on the test set from Phase 2 and record scores.

### Phase 7: User Interface & Deployment
**Goal:** Make it usable for a clinician.
- [ ] **Backend API**: Wrap the workflow in FastAPI.
- [ ] **Frontend**: Build a clean Streamlit or React interface.
    - Input: Patient ID, Clinical Query.
    - Output: Disclaimer, Answer, Safety Score (Red/Green indicator), Source Citations.
- [ ] **Documentation**: Write the final project report.

---

##  Tech Stack Recommendations
- **Language**: Python 3.10+
- **LLM Framework**:   LangGraph
- **Models**:
    - *Reasoning*: GPT-4o or Llama-3-70B
    - *Embeddings*: BioBERT or `all-MiniLM-L6-v2`
- **Database**: ChromaDB (Local)
- **Web App**: Streamlit (fastest for data apps)
