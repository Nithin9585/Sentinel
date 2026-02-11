from typing import List, Dict, Optional, TypedDict, Annotated
from pydantic import BaseModel, Field
from langgraph.graph import add_messages
import operator

class AgentState(TypedDict):
    """
    Shared state for all agents in the multi-agent system.
    This state is passed between agents and updated as the system processes queries.
    """
    # Input
    original_query: str
    preprocessed_query: Dict
    route: str  # "hybrid_rag" or "full_context"
    
    # Planning
    plan: List[str]  # Tasks from Planner
    current_task_index: int  # Track which task we're on
    
    # Research
    retrieved_context: List[Dict]  # Retrieved documents from RAG
    extracted_facts: List[str]  # Key facts extracted by Researcher
    
    # Generation
    draft_answer: str  # Initial answer generated
    
    # Verification
    verification_results: Dict  # Results from Verifier
    hallucination_flags: List[str]  # Any detected issues
    confidence_score: float  # 0-1 confidence in the answer
    
    # Safety
    safety_flags: List[str]  # Any safety concerns
    
    # Output
    final_answer: str  # The verified, safe answer
    sources: List[Dict]  # Source citations
    
    # Agent communication (messages between agents)
    messages: Annotated[List[Dict], add_messages]


class Task(BaseModel):
    """A single task in the plan."""
    description: str = Field(..., description="What needs to be done")
    completed: bool = Field(default=False)
    result: Optional[str] = Field(default=None, description="Result of the task")


class Plan(BaseModel):
    """The complete execution plan."""
    query: str
    tasks: List[Task]
    current_index: int = 0
    
    def get_current_task(self) -> Optional[Task]:
        """Get the current task to execute."""
        if self.current_index < len(self.tasks):
            return self.tasks[self.current_index]
        return None
    
    def mark_complete(self, result: str):
        """Mark current task as complete and move to next."""
        if self.current_index < len(self.tasks):
            self.tasks[self.current_index].completed = True
            self.tasks[self.current_index].result = result
            self.current_index += 1
    
    def is_complete(self) -> bool:
        """Check if all tasks are complete."""
        return self.current_index >= len(self.tasks)
    
    def get_summary(self) -> str:
        """Get a summary of the plan status."""
        completed = sum(1 for task in self.tasks if task.completed)
        total = len(self.tasks)
        
        summary = [f"Plan Progress: {completed}/{total} tasks completed\n"]
        
        for i, task in enumerate(self.tasks, 1):
            status = "[OK]" if task.completed else ""
            summary.append(f"{status} Task {i}: {task.description}")
            if task.result:
                summary.append(f"   Result: {task.result[:100]}...")
        
        return "\n".join(summary)


class Evidence(BaseModel):
    """Evidence/source for a claim."""
    patient_id: str
    clinical_note_snippet: str
    relevance_score: float
    claim: str  # The claim this evidence supports


class VerificationResult(BaseModel):
    """Result of verifying a generated answer."""
    is_accurate: bool
    confidence: float  # 0-1
    supported_claims: List[str]
    unsupported_claims: List[str]
    hallucination_detected: bool
    hallucination_details: Optional[str] = None
    safety_issues: List[str] = Field(default_factory=list)
    evidence: List[Evidence] = Field(default_factory=list)


# Helper functions for state management

def create_initial_state(query: str) -> AgentState:
    """Create initial state for a new query."""
    return AgentState(
        original_query=query,
        preprocessed_query={},
        route="",
        plan=[],
        current_task_index=0,
        retrieved_context=[],
        extracted_facts=[],
        draft_answer="",
        verification_results={},
        hallucination_flags=[],
        confidence_score=0.0,
        safety_flags=[],
        final_answer="",
        sources=[],
        messages=[]
    )


def add_agent_message(state: AgentState, agent: str, message: str) -> AgentState:
    """Add a message from an agent to the state."""
    state["messages"].append({
        "agent": agent,
        "message": message,
        "timestamp": None  # Could add timestamp if needed
    })
    return state


# Example usage
if __name__ == "__main__":
    print("[TEST] Testing State Management\n")
    
    # Create a sample plan
    plan = Plan(
        query="What treatment for diabetes in elderly?",
        tasks=[
            Task(description="Retrieve relevant patient records"),
            Task(description="Extract treatment information"),
            Task(description="Verify medical accuracy"),
            Task(description="Generate final answer")
        ]
    )
    
    print("Initial Plan:")
    print(plan.get_summary())
    print("\n" + "="*60 + "\n")
    
    # Simulate completing tasks
    current_task = plan.get_current_task()
    print(f"Current task: {current_task.description}")
    plan.mark_complete("Found 3 relevant patient records")
    
    print("\nUpdated Plan:")
    print(plan.get_summary())
    print("\n" + "="*60 + "\n")
    
    # Create verification result
    verification = VerificationResult(
        is_accurate=True,
        confidence=0.85,
        supported_claims=["Metformin is recommended for Type 2 diabetes"],
        unsupported_claims=[],
        hallucination_detected=False,
        safety_issues=[]
    )
    
    print("Verification Result:")
    print(f"  Accurate: {verification.is_accurate}")
    print(f"  Confidence: {verification.confidence}")
    print(f"  Supported Claims: {len(verification.supported_claims)}")
    print(f"  Hallucination: {verification.hallucination_detected}")
