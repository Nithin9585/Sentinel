from openai import OpenAI
import os
import json
from typing import List
from dotenv import load_dotenv
from .state import Plan, Task, AgentState

load_dotenv()

class PlannerAgent:
    """
    The Planner Agent breaks complex medical queries into actionable tasks.
    
    Role: The "Organizer" - Creates a step-by-step plan
    Example: "Get symptoms → Check drugs → Verify safety"
    
    Step 5 from ARCHITECTURE.md - Planner Agent component
    """
    
    def __init__(self, model: str = "llama-3.3-70b-versatile"):
        """
        Initialize the Planner Agent.
        
        Args:
            model: LLM model to use for planning
        """
        self.client = OpenAI(
            api_key=os.getenv("groq_api_key"),
            base_url="https://api.groq.com/openai/v1"
        )
        self.model = model
    
    def create_plan(self, query: str, query_type: str, route: str) -> Plan:
        """
        Create an execution plan for the query.
        
        Args:
            query: The user's medical query
            query_type: Type of query (diagnosis, treatment, drug_info, summary)
            route: Routing decision (hybrid_rag or full_context)
            
        Returns:
            Plan object with tasks
        """
        print(f"\n PLANNER AGENT: Creating plan for query")
        print(f"   Query: {query}")
        print(f"   Type: {query_type}")
        print(f"   Route: {route}")
        
        # Create the prompt for planning
        system_prompt = """You are a medical planning AI agent. Your job is to break down medical queries into clear, executable tasks.

For each query, create 3-5 specific tasks that need to be completed.

Guidelines:
- Keep tasks specific and actionable
- Tasks should be in logical order
- Focus on: retrieval, analysis, verification, and generation
- Consider medical safety at every step

Return your plan as a JSON object with this structure:
{
    "tasks": [
        {"description": "Task 1 description"},
        {"description": "Task 2 description"},
        ...
    ],
    "reasoning": "Brief explanation of the plan"
}"""

        user_prompt = f"""Create a plan for this medical query:

Query: {query}
Query Type: {query_type}
Processing Route: {route}

Break this down into 3-5 specific tasks."""

        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                response_format={"type": "json_object"},
                temperature=0.3
            )
            
            # Parse the response
            result = json.loads(response.choices[0].message.content)
            
            # Create Task objects
            tasks = [Task(description=task["description"]) for task in result["tasks"]]
            
            # Create and return Plan
            plan = Plan(query=query, tasks=tasks)
            
            print(f"\n[OK] Plan created with {len(tasks)} tasks:")
            for i, task in enumerate(tasks, 1):
                print(f"   {i}. {task.description}")
            
            if "reasoning" in result:
                print(f"\n[TIP] Reasoning: {result['reasoning']}")
            
            return plan
            
        except Exception as e:
            print(f" Error creating plan: {e}")
            # Fallback to default plan
            return self._create_default_plan(query, query_type)
    
    def _create_default_plan(self, query: str, query_type: str) -> Plan:
        """Create a default plan if LLM fails."""
        print("  Using default plan template")
        
        if query_type == "treatment":
            tasks = [
                Task(description="Retrieve patient records with similar conditions"),
                Task(description="Extract treatment recommendations from records"),
                Task(description="Verify treatments are evidence-based"),
                Task(description="Generate treatment summary with sources")
            ]
        elif query_type == "diagnosis":
            tasks = [
                Task(description="Retrieve records with similar symptoms"),
                Task(description="Extract diagnostic patterns"),
                Task(description="Verify diagnostic accuracy"),
                Task(description="Generate diagnosis explanation")
            ]
        elif query_type == "drug_info":
            tasks = [
                Task(description="Retrieve records mentioning the drug"),
                Task(description="Extract drug information and interactions"),
                Task(description="Check for safety warnings"),
                Task(description="Generate drug information summary")
            ]
        else:  # summary
            tasks = [
                Task(description="Retrieve patient records"),
                Task(description="Extract key medical information"),
                Task(description="Verify information completeness"),
                Task(description="Generate comprehensive summary")
            ]
        
        return Plan(query=query, tasks=tasks)
    
    def update_state(self, state: AgentState, plan: Plan) -> AgentState:
        """
        Update the agent state with the created plan.
        
        Args:
            state: Current agent state
            plan: The created plan
            
        Returns:
            Updated state
        """
        state["plan"] = [task.description for task in plan.tasks]
        state["current_task_index"] = 0
        state["messages"].append({
            "agent": "planner",
            "message": f"Created plan with {len(plan.tasks)} tasks",
        })
        return state


# Example usage and testing
if __name__ == "__main__":
    print("=" * 70)
    print(" PLANNER AGENT TEST")
    print("=" * 70)
    
    # Initialize planner
    planner = PlannerAgent()
    
    # Test queries
    test_cases = [
        {
            "query": "What treatment is recommended for elderly patients with diabetes?",
            "type": "treatment",
            "route": "hybrid_rag"
        },
        {
            "query": "Diagnose patient with chest pain and elevated troponin",
            "type": "diagnosis",
            "route": "full_context"
        },
        {
            "query": "What are the side effects of metformin?",
            "type": "drug_info",
            "route": "hybrid_rag"
        }
    ]
    
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'='*70}")
        print(f"TEST CASE {i}")
        print(f"{'='*70}")
        
        plan = planner.create_plan(
            query=test["query"],
            query_type=test["type"],
            route=test["route"]
        )
        
        print(f"\n Plan Summary:")
        print(plan.get_summary())
