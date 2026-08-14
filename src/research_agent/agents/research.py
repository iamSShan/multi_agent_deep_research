from langchain_core.messages import HumanMessage, SystemMessage

from ..llm import get_main_llm
from ..mcp.client import call_mcp_tool
from ..models import (
    Evidence,
    ResearchResult,
    ResearchTask,
)
from ..prompts import RESEARCHER_PROMPT

# Agent -> MCP tool mapping
AGENT_TOOL_MAP = {
    "web_researcher": "web_search",
    "academic_researcher": "academic_search",
    "news_researcher": "news_search",
    "data_researcher": "get_statistics",
    "technical_researcher": "technical_search",
    "industry_researcher": "industry_search",
    "policy_researcher": "policy_search",
    "financial_researcher": "financial_search",
    "contrarian_researcher": "contrarian_search",
}


async def run_research_worker(
    task: ResearchTask,
) -> ResearchResult:
    """
    Execute one specialist research task.

    This function is deliberately independent of LangGraph.

    That makes it easier to:
    - unit test
    - reuse
    - replace MCP tools
    - add retries
    - add specialist-specific logic
    """

    tool_name = AGENT_TOOL_MAP.get(task.agent)
    if not tool_name:
        raise ValueError(f"Unknown research agent: {task.agent}")

    # 1. Call external research capability through MCP.
    raw_result = await call_mcp_tool(
        tool_name,
        {
            "query": task.question,
        },
    )

    # 2. Ask Groq to analyze the retrieved material.
    llm = get_main_llm()
    response_model = llm.with_structured_output(ResearchResult)

    prompt = f"""
Research task:

ID:
{task.id}

Agent:
{task.agent}

Question:
{task.question}

Objective:
{task.objective}

MCP retrieved material:
{raw_result}

Analyze this material and produce structured evidence.

The returned agent must be:
{task.agent}

The returned task_id must be:
{task.id}
"""

    result = await response_model.ainvoke(
        [
            SystemMessage(content=RESEARCHER_PROMPT),
            HumanMessage(content=prompt),
        ]
    )

    return result
