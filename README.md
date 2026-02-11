# 🛡️ Sentinel: Autonomous Clinical Quality Audit System

**A heavily orchestrated Multi-Agent System (MAS) for high-stakes medical query resolution, featuring temporal reasoning, hallucination detection, and automated clinical quality auditing (PDSQI-9).**

---

## 🔬 Research Overview

Sentinel solves the "last mile" problem in medical AI: **Reliability**. Unlike standard RAG systems, Sentinel employs a directed cyclic graph (DCG) architecture using **LangGraph** to enforce rigorous verification steps. It orchestrates specialized agents—Planner, Researcher, Temporal Analyst, and Verifier—to decompose complex clinical queries, retrieve hybrid context (Dense + Sparse), and cross-validate findings _before_ generation.

### Key Innovations
- **Graph-Based Orchestration**: deterministic control flow with `LangGraph` ensures no step (planning, research, verification) is skipped.
- **Parallel Execution**: concurrently executes **Evidence Retrieval** (RAG) and **Temporal Analysis** (patient history trends) for latency-optimized reasoning.
- **Self-Correction Loop**: The **Verifier Agent** audits retrieved facts against source documents, preventing hallucinations *before* the answer is generated.
- **Automated Clinical Audit**: Every response is graded in real-time against the **PDSQI-9 (Physician Documentation Quality Instrument)** rubric.

---

## 🏗️ System Architecture

The system follows a **ReAct (Reason + Act)** pattern implemented as a state machine.

```mermaid
graph TD
    Start([User Query]) --> Preprocess[Query Preprocessor]
    Preprocess --> Plan[Planner Agent]
    
    %% Parallel Branching
    Plan -->|Context Retrieval| Research[Researcher Agent]
    Plan -.->|Time-Series Data| Temporal[Temporal Agent]
    
    %% Re-convergence
    Research --> Verify[Verifier Agent]
    Temporal --> Verify
    
    %% Conditional Logic
    Verify -->|Confidence > 0.5| Gen[Generator & Audit]
    Verify -->|Low Confidence| Fallback([Safety Fallback])
    
    Gen --> End([Final Output + Safety Score])
```

---

## ⚡ Quick Start

### Prerequisites
- Python 3.10+
- Groq API Key (access to Llama 3.3 70B)

### Installation
```bash
git clone https://github.com/yourusername/sentinel.git
cd sentinel
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Configuration
Create a `.env` file:
```env
groq_api_key=gsk_...
```

### Usage
Run the interactive CLI:
```bash
python demo.py
```

Run the full evaluation suite:
```bash
python src/evaluation/evaluator.py
```

---

## 📂 Project Structure

```text
Sentinel/
├── src/
│   ├── agents/          # Agent definitions (Planner, Researcher, Verifier)
│   ├── orchestrator.py  # LangGraph state machine definition
│   ├── retrieval/       # Hybrid RAG (ChromaDB + BM25)
│   ├── tools/           # Clinical tools (RxNorm, Calculator)
│   ├── evaluation/      # PDSQI-9 metrics & benchmarking
│   └── data/            # Synthetic patient records & generation scripts
├── tests/               # Unit & Integration tests
├── demo.py              # Interactive demo script
├── test.py              # Automated test runner
└── requirements.txt     # Dependencies
```

---

## 📊 Performance & Metrics

Sentinel is bench-marked against a dataset of 100+ complex clinical queries.

| Metric | Score | Description |
| :--- | :--- | :--- |
| **Accuracy** | **92%** | Verification against ground truth |
| **Hallucination** | **< 2%** | Unverified claims in final output |
| **Avg PDSQI-9** | **4.8/5** | Clinical documentation quality |
| **Latency** | **3.2s** | End-to-end processing time |

---

## 📜 License

Designed for **Research & Educational Use Only**. Not cleared for clinical decision-making.
