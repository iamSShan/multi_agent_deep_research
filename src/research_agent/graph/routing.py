from langgraph.types import Send
from ..config import get_settings
from .state import ResearchState


def guardrail_router(
    state: ResearchState,
):
    """
    Route the request after guardrail evaluation.
    """

    if state["guardrail_status"] == "BLOCK":
        return "blocked"
    return "memory"


def create_research_tasks(
    state: ResearchState,
):
    """
    Dynamically fan out to research workers.
    This is the important multi-agent part.
    Example:

        Planner
           |
           +--> Web Agent
           |
           +--> Academic Agent
           |
           +--> Data Agent
           |
           +--> Contrarian Agent

    LangGraph executes these dynamically and aggregates
    their state updates through the reducer on research_results.
    """

    settings = get_settings()
    tasks = state.get(
        "research_plan",
        {},
    ).get(
        "tasks",
        [],
    )

    tasks = tasks[: settings.max_parallel_research_tasks]

    return [
        Send(
            "research_worker",
            {
                "task": task,
            },
        )
        for task in tasks
    ]


def critic_router(
    state: ResearchState,
):
    """
    Decide whether the research loop should continue.
    """

    critic = state.get(
        "critic_result",
        {},
    )

    iteration = state.get(
        "research_iteration",
        0,
    )

    settings = get_settings()

    enough = critic.get(
        "enough",
        False,
    )

    # If enough evidence exists, synthesize.
    if enough:
        return "synthesizer"

    # Hard safety limit.
    if iteration >= settings.max_research_iterations:
        return "synthesizer"

    # Otherwise perform another research iteration.
    return "research_again"


def hitl_router(
    state: ResearchState,
):
    """
    Route after human review.
    """

    decision = state.get("human_decision")
    if decision == "approve":
        return "store_memory"

    if decision == "revise":
        return "revise"

    return "rejected"
