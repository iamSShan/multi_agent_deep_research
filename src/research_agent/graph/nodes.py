import json
import uuid

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.runtime import Runtime
from langgraph.types import interrupt

from ..agents.research import run_research_worker
from ..llm import get_fast_llm, get_main_llm
from ..models import (
    CriticResult,
    FactCheckResult,
    GuardrailDecision,
    ResearchPlan,
    ResearchTask,
    SupervisorDecision,
)
from ..prompts import (
    CRITIC_PROMPT,
    FACT_CHECKER_PROMPT,
    GUARDRAIL_PROMPT,
    PLANNER_PROMPT,
    SUPERVISOR_PROMPT,
    SYNTHESIZER_PROMPT,
)
from .state import ResearchState


# INPUT GUARDRAIL
async def input_guardrail(
    state: ResearchState,
):
    """
    First node in the graph.

    The request cannot enter the expensive research workflow
    until it passes this node.
    """

    llm = get_fast_llm()
    structured_llm = llm.with_structured_output(GuardrailDecision)
    result = await structured_llm.ainvoke(
        [
            SystemMessage(content=GUARDRAIL_PROMPT),
            HumanMessage(content=state["question"]),
        ]
    )

    return {
        "guardrail_status": result.decision,
        "guardrail_reason": result.reason,
    }


# MEMORY SEARCH
async def load_memory(
    state: ResearchState,
    runtime: Runtime,
):
    """
    Search long-term memory before the Supervisor plans research.

    Runtime.store is backed by PostgreSQL in production.
    """

    question = state["question"]
    namespace = (
        "single_user",
        "research_memory",
    )

    memories = await runtime.store.asearch(
        namespace,
        query=question,
        limit=5,
    )

    if not memories:
        return {"memory_context": "No previous research memory found."}

    formatted = []
    for memory in memories:
        value = memory.value
        formatted.append(
            json.dumps(
                value,
                ensure_ascii=False,
                default=str,
            )
        )

    return {"memory_context": "\n\n".join(formatted)}


# SUPERVISOR
async def supervisor(
    state: ResearchState,
):
    """
    Decide which specialist agents are required.
    """

    llm = get_main_llm()
    structured_llm = llm.with_structured_output(SupervisorDecision)
    prompt = f"""
User question:
{state["question"]}

Previous memory:
{state.get("memory_context", "None")}

Select only the specialists required for this question.
"""
    result = await structured_llm.ainvoke(
        [
            SystemMessage(content=SUPERVISOR_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return {"selected_agents": result.selected_agents}


# PLANNER
async def planner(
    state: ResearchState,
):
    """
    Convert selected agents into concrete research tasks.
    """

    llm = get_main_llm()
    structured_llm = llm.with_structured_output(ResearchPlan)
    prompt = f"""
Question:
{state["question"]}

Selected agents:
{state["selected_agents"]}

Previous memory:
{state.get("memory_context", "None")}

Create a concrete research plan.
"""

    result = await structured_llm.ainvoke(
        [
            SystemMessage(content=PLANNER_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    # Safety guard against an LLM generating too many tasks.
    tasks = result.tasks[:8]

    return {"research_plan": {"tasks": [task.model_dump() for task in tasks]}}


# RESEARCH WORKER
async def research_worker(
    state: dict,
):
    """
    Worker invoked dynamically by LangGraph Send.
    Each worker receives one ResearchTask.
    """

    task = ResearchTask.model_validate(state["task"])
    result = await run_research_worker(task)

    return {"research_results": [result.model_dump()]}


# FACT CHECKER
async def fact_checker(
    state: ResearchState,
):
    """
    Verify all important research claims.
    """

    llm = get_main_llm()
    structured_llm = llm.with_structured_output(FactCheckResult)

    prompt = f"""
Original question:
{state["question"]}

Research results:
{json.dumps(
    state.get("research_results", []),
    indent=2,
    ensure_ascii=False,
)}

Verify the important claims.
"""

    result = await structured_llm.ainvoke(
        [
            SystemMessage(content=FACT_CHECKER_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return {"fact_check_results": result.model_dump()}


# CRITIC
async def critic(
    state: ResearchState,
):
    """
    Decide whether another research iteration is required.
    """

    llm = get_main_llm()
    structured_llm = llm.with_structured_output(CriticResult)

    prompt = f"""
Original question:
{state["question"]}

Current research:
{json.dumps(
    state.get("research_results", []),
    indent=2,
    ensure_ascii=False,
)}

Fact checks:
{json.dumps(
    state.get("fact_check_results", {}),
    indent=2,
    ensure_ascii=False,
)}

Current iteration:
{state.get("research_iteration", 0)}
"""

    result = await structured_llm.ainvoke(
        [
            SystemMessage(content=CRITIC_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return {"critic_result": result.model_dump()}


# PREPARE NEXT RESEARCH
async def prepare_research_again(
    state: ResearchState,
):
    """
    Convert critic feedback into a new planning context.

    We deliberately return to the Supervisor rather than
    blindly running the same agents again.
    """

    iteration = state.get(
        "research_iteration",
        0,
    )

    critic_result = state.get(
        "critic_result",
        {},
    )

    missing_topics = critic_result.get(
        "missing_topics",
        [],
    )

    return {
        "research_iteration": iteration + 1,
        "human_feedback": (
            "The critic identified these missing topics: " + ", ".join(missing_topics)
        ),
    }


# SYNTHESIZER
async def synthesizer(
    state: ResearchState,
):
    """
    Produce the draft report.
    This report is NOT final yet.
    HITL must approve it.
    """

    llm = get_main_llm()

    prompt = f"""
Question:
{state["question"]}

Research evidence:
{json.dumps(
    state.get("research_results", []),
    indent=2,
    ensure_ascii=False,
)}

Fact-check results:
{json.dumps(
    state.get("fact_check_results", {}),
    indent=2,
    ensure_ascii=False,
)}

Critic:
{json.dumps(
    state.get("critic_result", {}),
    indent=2,
    ensure_ascii=False,
)}
"""

    result = await llm.ainvoke(
        [
            SystemMessage(content=SYNTHESIZER_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return {"draft_report": result.content}


# HITL
async def human_review(
    state: ResearchState,
):
    """
    Pause the graph and request human approval.
    LangGraph persists the graph state at the interrupt.
    """

    decision = interrupt(
        {
            "type": "research_review",
            "message": (
                "Review the research report and choose " "approve, revise, or reject."
            ),
            "report": state["draft_report"],
            "research_iteration": state.get(
                "research_iteration",
                0,
            ),
            "critic": state.get(
                "critic_result",
                {},
            ),
        }
    )

    # APPROVE
    if decision.get("decision") == "approve":

        return {
            "human_decision": "approve",
            "final_report": state["draft_report"],
        }

    # REJECT
    if decision.get("decision") == "reject":

        return {
            "human_decision": "reject",
            "human_feedback": (decision.get("feedback") or "Report rejected by user."),
        }

    # REVISE
    return {
        "human_decision": "revise",
        "human_feedback": (decision.get("feedback") or "User requested revisions."),
    }


# STORE MEMORY
async def store_memory(
    state: ResearchState,
    runtime: Runtime,
):
    """
    Save approved research into long-term memory.
    We intentionally store only after human approval.

    That prevents low-quality drafts from becoming future
    "knowledge".
    """

    if state.get("human_decision") != "approve":
        return {}

    namespace = (
        "single_user",
        "research_memory",
    )

    memory_id = str(uuid.uuid4())
    memory = {
        "type": "research_report",
        "question": state["question"],
        "summary": state.get(
            "draft_report",
            "",
        )[:12000],
        "sources": state.get(
            "research_results",
            [],
        ),
        "fact_checks": state.get(
            "fact_check_results",
            {},
        ),
    }

    await runtime.store.aput(
        namespace,
        memory_id,
        memory,
    )

    return {}
