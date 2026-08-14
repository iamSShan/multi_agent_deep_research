from research_agent.models import (
    CriticResult,
    GuardrailDecision,
    ResearchTask,
)


def test_guardrail_schema():
    result = GuardrailDecision(
        decision="PASS",
        reason="Normal research question.",
    )

    assert result.decision == "PASS"


def test_research_task_schema():
    task = ResearchTask(
        id="task_1",
        agent="web_researcher",
        question="What is Rust?",
        objective="Understand Rust adoption.",
    )

    assert task.agent == "web_researcher"


def test_critic_schema():
    result = CriticResult(
        enough=False,
        missing_topics=[
            "job market",
        ],
        reason="More evidence is required.",
    )

    assert not result.enough
