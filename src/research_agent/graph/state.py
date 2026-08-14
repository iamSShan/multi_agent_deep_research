import operator
from typing import Annotated, Any
from typing_extensions import TypedDict


class ResearchState(TypedDict, total=False):
    """
    Global state for one research workflow.

    LangGraph persists this state through the checkpointer.

    Important:

    Lists that receive parallel worker results use reducers.
    Otherwise parallel workers could overwrite each other's results.
    """

    # Request
    question: str

    # Guardrail
    guardrail_status: str
    guardrail_reason: str

    # Memory
    memory_context: str

    # Planning
    selected_agents: list[str]
    research_plan: dict[str, Any]

    # Parallel research
    research_results: Annotated[
        list[dict[str, Any]],
        operator.add,
    ]

    # Fact checking
    fact_check_results: dict[str, Any]

    # Critic
    critic_result: dict[str, Any]
    research_iteration: int

    # Final report
    draft_report: str
    final_report: str | None

    # HITL
    human_decision: str | None
    human_feedback: str | None
