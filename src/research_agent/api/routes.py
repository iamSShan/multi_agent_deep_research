import uuid
from fastapi import APIRouter, HTTPException
from langgraph.types import Command

from .schemas import (
    HITLRequest,
    ResearchRequest,
)
from ..graph import runtime

router = APIRouter()


def graph_config(
    thread_id: str,
):
    """
    Every research workflow gets its own thread ID.
    The checkpointer uses this ID to resume the workflow later.
    """

    return {
        "configurable": {
            "thread_id": thread_id,
        }
    }


# START RESEARCH
@router.post("/research")
async def start_research(
    request: ResearchRequest,
):
    """
    Start a research workflow.

    The graph may:

    - complete
    - block the request
    - pause at HITL
    """

    thread_id = str(uuid.uuid4())
    config = graph_config(thread_id)
    result = await runtime.graph.ainvoke(
        {
            "question": request.question,
            "research_iteration": 0,
            "research_results": [],
        },
        config=config,
    )

    # HITL interrupt
    if "__interrupt__" in result:

        return {
            "thread_id": thread_id,
            "status": "waiting_for_human",
            "interrupt": [item.value for item in result["__interrupt__"]],
        }

    # Normal completion/block
    if result.get("guardrail_status") == "BLOCK":

        return {
            "thread_id": thread_id,
            "status": "blocked",
            "reason": result.get("guardrail_reason"),
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "result": result,
    }


# HITL REVIEW
@router.post("/research/{thread_id}/review")
async def review_research(
    thread_id: str,
    request: HITLRequest,
):
    """
    Resume a paused research workflow.

    IMPORTANT:
    Command(resume=...) is how LangGraph resumes an
    interrupt.
    """

    config = graph_config(thread_id)

    # Verify the thread exists.
    snapshot = await runtime.graph.aget_state(config)

    if snapshot is None:
        raise HTTPException(
            status_code=404,
            detail="Research thread not found.",
        )

    # Resume the interrupt.
    result = await runtime.graph.ainvoke(
        Command(
            resume={
                "decision": request.decision,
                "feedback": request.feedback,
            }
        ),
        config=config,
    )

    # Another HITL pause may occur after revision.
    if "__interrupt__" in result:

        return {
            "thread_id": thread_id,
            "status": "waiting_for_human",
            "interrupt": [item.value for item in result["__interrupt__"]],
        }

    return {
        "thread_id": thread_id,
        "status": "completed",
        "result": result,
    }


# GET CURRENT STATE
@router.get("/research/{thread_id}")
async def get_research_state(
    thread_id: str,
):
    """
    Useful for frontend polling/debugging.
    """

    config = graph_config(thread_id)
    snapshot = await runtime.graph.aget_state(config)

    if snapshot is None:
        raise HTTPException(
            status_code=404,
            detail="Research thread not found.",
        )

    return {
        "thread_id": thread_id,
        "values": snapshot.values,
        "next": snapshot.next,
    }
