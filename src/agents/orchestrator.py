"""
LangGraph-based Multi-Agent Orchestrator for The Sentinel.

Uses LangGraph's StateGraph for proper graph-based agent orchestration.
Implements the ReAct pattern with:
- State management
- Node-based agents
- Conditional edges
- Graph compilation
- Parallel Execution (Temporal + Research)
"""

from typing import TypedDict, Annotated, Sequence, List
import operator
from langgraph.graph import StateGraph, END
from openai import OpenAI
import os
from dotenv import load_dotenv

from utils.preprocessing import QueryPreprocessor
from retrieval.context_router import ContextRouter
from agents.planner import PlannerAgent
from agents.researcher import ResearcherAgent
from agents.verifier import VerifierAgent
from agents.temporal import TemporalAgent
from evaluation.metrics import PDSQIMetric
from sentinel.clinical_guard import ClinicalGuard

load_dotenv()


# ============================================================
# STATE DEFINITION
# ============================================================

class AgentState(TypedDict):
    """
    State that flows through the LangGraph.
    
    Each node updates specific keys in this state.
    Annotated keys use reducers (like operator.add for lists) to handle updates.
    """
    # Input (Immutable usually)
    query: str
    
    # Preprocessing
    preprocessed_query: dict
    route: str
    complexity: float
    
    # Planning
    plan: dict
    tasks: list
    
    # Research (Parallel Execution Safe)
    documents: Annotated[List[dict], operator.add]
    facts: Annotated[List[str], operator.add]
    sources: Annotated[List[dict], operator.add] # Append sources
    
    # Temporal Analysis
    temporal_trends: list
    timeline: list
    
    # Verification
    verified_facts: list
    confidence: float
    is_accurate: bool
    hallucination_detected: bool
    safety_issues: list
    verification_details: dict
    
    # Final output
    final_answer: str
    
    # Metadata
    metadata: dict
    
    # Messages for tracking
    messages: Annotated[List[str], operator.add]


# ============================================================
# ORCHESTRATOR CLASS
# ============================================================

class SentinelGraph:
    """LangGraph-based orchestrator for The Sentinel."""
    
    def __init__(self, records_path: str = "src/data/records/patients.json"):
        """Initialize the graph and all agents."""
        
        print("\n[INIT] Initializing LangGraph Multi-Agent System...")
        print("="*70)
        
        # Initialize components
        self.preprocessor = QueryPreprocessor()
        self.router = ContextRouter()
        self.planner = PlannerAgent()
        self.researcher = ResearcherAgent(records_path)
        self.verifier = VerifierAgent()
        self.temporal_agent = TemporalAgent(records_path)
        
        # LLM for answer generation
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = "llama-3.3-70b-versatile"
        
        # Build the graph
        self.graph = self._build_graph()
        
        print("[OK] LangGraph compiled and ready")
        print("="*70)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        
        # Create the graph
        workflow = StateGraph(AgentState)
        
        # Add nodes
        workflow.add_node("preprocess", self.preprocess_node)
        workflow.add_node("plan", self.plan_node)
        workflow.add_node("research", self.research_node)
        workflow.add_node("temporal_analysis", self.temporal_node)
        workflow.add_node("verify", self.verify_node)
        workflow.add_node("generate_answer", self.generate_answer_node)
        
        # Define edges
        workflow.set_entry_point("preprocess")
        workflow.add_edge("preprocess", "plan")
        
        # Parallel Execution: Plan -> Research AND Plan -> Temporal
        # In LangGraph, we can define parallel branches (Fan-out)
        workflow.add_edge("plan", "research")
        workflow.add_conditional_edges(
            "plan",
            self.should_run_temporal,
            {
                "yes": "temporal_analysis",
                "no": "verify" # Skip temporal if not needed
            }
        )

        # Re-convergence: Both lead to Verify (Fan-in)
        workflow.add_edge("research", "verify")
        workflow.add_edge("temporal_analysis", "verify")
        
        # Conditional edge: verify -> answer or retry
        workflow.add_conditional_edges(
            "verify",
            self.should_generate_answer,
            {
                "generate": "generate_answer",
                "end": END
            }
        )
        
        workflow.add_edge("generate_answer", END)
        
        # Compile the graph
        return workflow.compile()
    
    # ============================================================
    # NODE IMPLEMENTATIONS
    # ============================================================
    
    def preprocess_node(self, state: AgentState) -> dict:
        """Node 1: Preprocess and route the query."""
        
        print("\n[1] PREPROCESS NODE")
        print("-"*70)
        
        query = state["query"]
        
        # Preprocess
        preprocessed = self.preprocessor.preprocess(query)
        route_decision = self.router.route_query(query)
        
        print(f"   Query type: {preprocessed['type']}")
        print(f"   Route: {route_decision['route']}")
        print(f"   Complexity: {route_decision['complexity_score']}/10")
        
        # Return updates only
        return {
            "preprocessed_query": preprocessed,
            "route": route_decision["route"],
            "complexity": route_decision["complexity_score"],
            "messages": [f"Preprocessed query: {preprocessed['normalized']}"],
            "metadata": {
                "query_type": preprocessed['type'],
                "route": route_decision['route'],
                "complexity": route_decision['complexity_score']
            }
        }
    
    def plan_node(self, state: AgentState) -> dict:
        """Node 2: Create execution plan."""
        
        print("\n[2] PLAN NODE")
        print("-"*70)
        
        preprocessed = state["preprocessed_query"]
        
        # Create plan
        plan = self.planner.create_plan(
            query=preprocessed['normalized'],
            query_type=preprocessed['type'],
            route=state['route']
        )
        
        print(f"   Created {len(plan.tasks)} tasks")
        
        # Return updates only
        return {
            "plan": {
                "goal": plan.query, # Use query as goal
                "num_tasks": len(plan.tasks)
            },
            "tasks": [
                {
                    "id": f"task_{i}",
                    "description": task.description,
                    "priority": "high"
                }
                for i, task in enumerate(plan.tasks, 1)
            ]
        }
    
    def research_node(self, state: AgentState) -> dict:
        """Node 3a: Execute research (RAG)."""
        
        print("\n[3a] RESEARCH NODE (RAG)")
        print("-"*70)
        
        preprocessed = state["preprocessed_query"]
        tasks = state.get("tasks", [])
        
        # Get research task
        research_task = tasks[0]["description"] if tasks else "Retrieve relevant information"
        
        # Execute research
        research_result = self.researcher.research(
            task=research_task,
            query=preprocessed['normalized'],
            top_k=5
        )
        
        print(f"   Retrieved: {research_result['num_documents']} documents")
        print(f"   Extracted: {research_result['num_facts']} facts")
        
        # Filter out empty/junk EXTERNAL documents that have no real content
        valid_documents = [
            doc for doc in research_result['documents']
            if doc.get('clinical_note', 'N/A') != 'N/A' or (
                doc.get('claim', '') and doc.get('claim', '') != 'N/A'
            )
        ]
        
        # Return updates only
        # Note: 'documents', 'facts', 'sources', 'messages' are annotated with operator.add
        return {
            "documents": valid_documents,
            "facts": research_result['facts'],
            "sources": valid_documents,
            "messages": [f"Retrieved {len(valid_documents)} documents (filtered from {research_result['num_documents']})"],
            # Metadata merge needs care if parallel, but usually one writer keeps it simple.
            # We'll skip metadata update for now to avoid conflict or need reducer
        }

    def temporal_node(self, state: AgentState) -> dict:
        """Node 3b: Analyze temporal trends (Parallel)."""
        
        print("\n[3b] TEMPORAL ANALYSIS NODE")
        print("-"*70)
        
        query = state["query"]
        
        # Analyze
        analysis = self.temporal_agent.analyze_history(query)
        
        print(f"   Trends Found: {len(analysis.get('trends', []))}")
        print(f"   Timeline Events: {len(analysis.get('timeline', []))}")
        
        # Merge temporal findings into facts for verification
        temporal_facts = [
            f"Trend: {t['metric']} is {t['trend']} ({t['details']})" 
            for t in analysis.get('trends', [])
        ]
        
        # Return updates only
        return {
            "temporal_trends": analysis.get('trends', []),
            "timeline": analysis.get('timeline', []),
            "facts": temporal_facts, # Will be APPENDED to facts list
            "messages": [f"Analyzed temporal history..."]
        }
    
    def verify_node(self, state: AgentState) -> dict:
        """Node 4: Verify extracted facts."""
        
        print("\n[4] VERIFY NODE")
        print("-"*70)
        
        facts = state.get("facts", [])
        documents = state.get("documents", [])
        
        # Verify facts
        verification = self.verifier.verify_facts(
            facts=facts,
            source_documents=documents
        )
        
        print(f"   Confidence: {verification.confidence:.0%}")
        print(f"   Accurate: {verification.is_accurate}")
        print(f"   Supported: {len(verification.supported_claims)}/{len(facts)} facts")
        
        # Return updates only
        return {
            "verified_facts": verification.supported_claims,
            "confidence": verification.confidence,
            "is_accurate": verification.is_accurate,
            "hallucination_detected": verification.hallucination_detected,
            "safety_issues": verification.safety_issues,
            "verification_details": {
                "supported": len(verification.supported_claims),
                "unsupported": len(verification.unsupported_claims),
                "total": len(facts)
            },
            "metadata": {"num_facts_verified": len(verification.supported_claims)}
        }
    
    def generate_answer_node(self, state: AgentState) -> dict:
        """Node 5: Generate final answer with Quality Evaluation + Clinical Guard."""
        
        print("\n[5] GENERATE ANSWER NODE")
        print("-"*70)
        
        query = state["query"]
        verified_facts = state.get("verified_facts", state.get("facts", []))
        sources = state.get("sources", [])
        
        # Generate answer
        answer = self._generate_answer(query, verified_facts, sources)
        
        # ---- LEVEL 2: CLINICAL GUARD ----
        print("   [CLINICAL GUARD] Running Level 2 Safety Audit...")
        clinical_guard = ClinicalGuard()
        guard_result = clinical_guard.audit_answer(answer, query, verified_facts)
        
        # If clinical guard found alerts, use the amended answer
        if guard_result["alerts"]:
            answer = guard_result["amended_answer"]
            high_count = sum(1 for a in guard_result["alerts"] if a["severity"] == "HIGH")
            print(f"   [CLINICAL GUARD] {len(guard_result['alerts'])} alerts ({high_count} critical)")
        else:
            print("   [CLINICAL GUARD] No clinical safety issues")
        
        # QUALITY AUDIT (LLM-as-a-Judge)
        print("   [AUDIT] Assessing PDSQI-9 Quality Score...")
        pdsqi = PDSQIMetric()
        context_str = "\n".join([f"- {f}" for f in verified_facts])
        audit_result = pdsqi.evaluate(query, answer, context_str)
        
        score = audit_result.get("overall_score", 0.0)
        print(f"   [SCORE] PDSQI-9 Quality Score: {score}/5.0")
        
        # Append Quality Badge to Answer
        final_answer = f"{answer}\n\n---\n**Quality Score: {score}/5** (PDSQI-9 Clinical Audit)"
        if score < 3.0:
            final_answer += "\n\n*Warning: Low quality score. Please verify with primary sources.*"
            
        print(f"   Generated: {len(final_answer)} characters")
        
        # Merge clinical guard alerts into safety_issues
        clinical_safety_issues = [
            f"[{a['type']}] {a['message']}" for a in guard_result.get("alerts", [])
            if a["severity"] == "HIGH"
        ]
        
        # Return updates only
        return {
            "final_answer": final_answer,
            "safety_issues": clinical_safety_issues,
            "hallucination_detected": not guard_result.get("safe", True),
            "metadata": {
                "quality_score": score,
                "audit_feedback": audit_result,
                "clinical_guard": {
                    "alerts": len(guard_result.get("alerts", [])),
                    "safe": guard_result.get("safe", True),
                    "drugs_detected": guard_result.get("drugs_detected", []),
                }
            },
            "messages": [f"Answer generated (Score: {score}/5, Clinical Alerts: {len(guard_result.get('alerts', []))})"],
        }
    
    def _generate_answer(self, query: str, facts: list, sources: list) -> str:
        """Generate answer using LLM."""
        
        facts_str = "\n".join([f"- {fact}" for fact in facts])
        sources_str = "\n".join([
            f"Source {i}: Patient {src.get('patient_id', 'unknown')[:8]}..."
            for i, src in enumerate(sources[:3], 1)
        ])
        
        system_prompt = """You are a medical AI assistant. Generate a clear, accurate answer based ONLY on the provided verified facts.

Guidelines:
- Use only the provided facts
- Be clear and concise
- Include relevant medical details
- Add appropriate medical disclaimers
- Do NOT add information not in the facts"""

        user_prompt = f"""Question: {query}

Verified Facts:
{facts_str}

Sources:
{sources_str}

Generate a comprehensive answer based on these verified facts."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                temperature=0.3
            )
            
            return response.choices[0].message.content
            
        except Exception as e:
            print(f"   [ERROR] Error generating answer: {e}")
            return f"Based on the retrieved information: {facts_str}"
    
    # ============================================================
    # CONDITIONAL LOGIC
    # ============================================================
    
    def should_run_temporal(self, state: AgentState) -> str:
        """Decide if temporal analysis is needed."""
        # Check if it's a temporal query based on complexity or explicit type
        complexity = state.get("complexity", 0)
        query_type = state["metadata"].get("query_type")
        
        # Trigger temporal analysis for:
        # 1. Complex queries (> 7.0)
        # 2. History/Progression queries
        # 3. Summary requests
        
        if complexity > 7.0 or query_type in ["history", "prognosis", "summary"]:
            print(f"   [DECISION] Triggering Temporal Analysis (Complexity: {complexity})")
            return "yes"
            
        return "no"

    def should_generate_answer(self, state: AgentState) -> str:
        """Decide whether to generate answer or end."""
        
        # Check if we have enough confidence
        confidence = state.get("confidence", 0.0)
        verified_facts = state.get("verified_facts", [])
        
        if confidence >= 0.5 and len(verified_facts) > 0:
            return "generate"
        else:
            print("\n   [WARNING] Low confidence or no verified facts")
            return "end"
    
    # ============================================================
    # PUBLIC INTERFACE
    # ============================================================
    
    def process_query(self, query: str) -> dict:
        """
        Process a query through the LangGraph.
        
        Args:
            query: User's medical query
            
        Returns:
            Final state with answer and metadata
        """
        
        print("\n" + "="*70)
        print("LANGGRAPH EXECUTION: Processing Query")
        print("="*70)
        print(f"Query: {query}\n")
        
        # Initialize state
        initial_state = {
            "query": query,
            "messages": [],
            "metadata": {},
            "facts": [],
            "documents": [],
            "tasks": []
        }
        
        # Execute graph
        final_state = self.graph.invoke(initial_state)
        
        # Consolidate metadata from top-level state
        final_metadata = final_state.get("metadata", {})
        final_metadata["route"] = final_state.get("route", "N/A")
        final_metadata["complexity"] = final_state.get("complexity", 0.0)

        # Format result
        result = {
            "query": query,
            "answer": final_state.get("final_answer", "Unable to generate answer"),
            "confidence": final_state.get("confidence", 0.0),
            "verified": final_state.get("is_accurate", False),
            "hallucination_detected": final_state.get("hallucination_detected", False),
            "safety_issues": final_state.get("safety_issues", []),
            "sources": final_state.get("sources", []),
            "metadata": final_metadata,
            "execution_path": final_state.get("messages", [])
        }
        
        return result
    
    def display_result(self, result: dict):
        """Display the result."""
        
        print("\n" + "="*70)
        print("[SUCCESS] FINAL RESULT")
        print("="*70)
        
        print(f"\nQuery: {result['query']}")
        print(f"\n[ANSWER] Answer:")
        print(f"{result['answer']}")
        
        print(f"\n[STATS] Metrics:")
        print(f"   Confidence: {result['confidence']:.0%}")
        
        # Nuanced verification status
        if result['verified']:
            verify_status = "[OK] Fully Verified"
        elif result['confidence'] > 0.8:
            verify_status = "[WARNING] Partially Verified (High Confidence)"
        else:
            verify_status = "[ERROR] Not Verified"
            
        print(f"   Status: {verify_status}")
        print(f"   Hallucination: {'[WARNING] Detected' if result['hallucination_detected'] else '[OK] None'}")
        
        if result['safety_issues']:
            print(f"\n[WARNING] Safety Issues:")
            for issue in result['safety_issues']:
                print(f"   - {issue}")
        
        print(f"\n[INFO] Processing:")
        print(f"   Route: {result['metadata'].get('route', 'N/A')}")
        print(f"   Complexity: {result['metadata'].get('complexity', 0.0):.1f}/10")
        
        print(f"\n[INFO] Execution Path:")
        for msg in result.get('execution_path', []):
            print(f"   - {msg}")


if __name__ == "__main__":
    records_path = "src/data/records/patients.json"
    if os.path.exists(records_path):
        sentinel = SentinelGraph(records_path)
        result = sentinel.process_query("What is the trend of renal function for elderly patients?")
        sentinel.display_result(result) 
