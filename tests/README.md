# Test Suite for The Sentinel

This directory contains all test files for the project.

## [START] Quick Start - Run All Tests

### Run Everything with One Command
```bash
python run_all_tests.py
```
This runs all Phase 3 and Phase 4 tests automatically!

**Skip prompts (for CI/CD)**:
```bash
python run_all_tests.py --no-prompts
```

---

## Test Files

### Phase 3: Retrieval System
- **`test_retrieval_pipeline.py`** - Tests query preprocessing, context routing, and hybrid RAG

### Phase 4: Multi-Agent System  
- **`test_agents.py`** - Tests Planner, Researcher, Verifier agents and orchestrator

## Running Tests

### Run All Retrieval Tests
```bash
python tests/test_retrieval_pipeline.py
# OR
python -m tests.test_retrieval_pipeline
```

### Run All Agent Tests
```bash
python tests/test_agents.py
# OR
python -m tests.test_agents
```

### Run Individual Agent Tests
```bash
python tests/test_agents.py --individual
```

### Run from Project Root
```bash
# Make sure you're in the project root directory
cd C:\Users\Nithi\OneDrive\Pictures\Desktop\Sentinel

# Then run tests
python tests/test_retrieval_pipeline.py
python tests/test_agents.py
```

## Test Structure

```
tests/
 __init__.py                    # Package init
 README.md                      # This file
 test_retrieval_pipeline.py     # Phase 3 tests
 test_agents.py                 # Phase 4 tests
```

## Requirements

All tests require:
- Virtual environment activated
- Dependencies installed (`pip install -r requirements.txt`)
- Patient data generated (`python src/data/generation.py`)
- Groq API key in `.env` file

## What Each Test Does

### Retrieval Pipeline Tests
1. **Query Preprocessing** - Normalizes medical terms, classifies queries
2. **Context Router** - Routes queries based on complexity
3. **Hybrid RAG** - Tests dense + sparse retrieval with fusion
4. **Full Pipeline** - End-to-end retrieval workflow

### Agent Tests
1. **Planner Agent** - Creates execution plans
2. **Researcher Agent** - Retrieves context and extracts facts
3. **Verifier Agent** - Validates accuracy and detects hallucinations
4. **Orchestrator** - Complete ReAct loop with all agents

## Expected Output

Tests will show:
- [OK] Success indicators for passing tests
- [STATS] Statistics (documents retrieved, facts extracted, etc.)
- [TIP] Sample outputs and results
- [WARNING] Warnings if data is missing

## Troubleshooting

**Error: "Patient records not found"**
```bash
python src/data/generation.py
```

**Error: Import errors**
- Make sure you're running from project root
- Check that `src/` is in the Python path

**Error: API errors**
- Check `.env` file has `groq_api_key`
- Verify API key is valid and has credits
