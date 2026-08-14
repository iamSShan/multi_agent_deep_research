from typing import Literal
from pydantic import BaseModel, Field


class ResearchRequest(BaseModel):
    """
    Start a new research workflow.
    """

    question: str = Field(
        min_length=5,
        max_length=10_000,
    )


class ResearchResponse(BaseModel):
    """
    Response returned when starting research.
    """

    thread_id: str
    status: str
    result: dict


class HITLRequest(BaseModel):
    """
    Human review response.
    """

    decision: Literal[
        "approve",
        "revise",
        "reject",
    ]
    feedback: str | None = None
