from typing import Literal

from pydantic import BaseModel, Field


# GUARDRAIL
class GuardrailDecision(BaseModel):
    """
    Decision returned by the input guardrail.
    """

    decision: Literal["PASS", "BLOCK"]
    reason: str


# SUPERVISOR
class SupervisorDecision(BaseModel):
    """
    Supervisor decides which specialist agents are useful.
    """

    selected_agents: list[str] = Field(default_factory=list)
    reason: str


# PLANNER
class ResearchTask(BaseModel):
    """
    One concrete research task.
    Each task is later sent to one research worker using
    LangGraph's Send API.
    """

    id: str
    agent: str
    question: str
    objective: str


class ResearchPlan(BaseModel):
    """
    Complete research plan.
    """

    tasks: list[ResearchTask] = Field(default_factory=list)


# EVIDENCE
class Evidence(BaseModel):
    """
    A single research finding.
    This is intentionally structured rather than passing
    arbitrary dictionaries around the graph.
    """

    claim: str
    evidence: str
    source_title: str
    source_url: str
    source_type: str
    published_at: str | None = None
    confidence: float = Field(
        ge=0,
        le=1,
        default=0.5,
    )


class ResearchResult(BaseModel):
    """
    Output produced by a research worker.
    """

    agent: str
    task_id: str
    findings: list[Evidence] = Field(default_factory=list)
    summary: str = ""


# FACT CHECK
class FactCheckClaim(BaseModel):
    """
    Verification result for a claim.
    """

    claim: str
    status: Literal[
        "supported",
        "unsupported",
        "conflicting",
        "uncertain",
    ]
    reason: str
    confidence: float = Field(
        ge=0,
        le=1,
        default=0.5,
    )


class FactCheckResult(BaseModel):
    """
    Complete fact-checking output.
    """

    claims: list[FactCheckClaim] = Field(default_factory=list)


# CRITIC
class CriticResult(BaseModel):
    """
    Determines whether another research iteration is required.
    """

    enough: bool
    missing_topics: list[str] = Field(default_factory=list)
    reason: str


# HITL
class HITLDecision(BaseModel):
    """
    Human decision from the frontend/API.
    """

    decision: Literal[
        "approve",
        "revise",
        "reject",
    ]
    feedback: str | None = None
