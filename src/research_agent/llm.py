from langchain_groq import ChatGroq
from .config import get_settings


def get_main_llm() -> ChatGroq:
    """
    Main reasoning model.

    Used for:
    - Supervisor
    - Planner
    - Research analysis
    - Fact checking
    - Critic
    - Synthesis
    """

    settings = get_settings()
    return ChatGroq(
        model=settings.groq_model,
        temperature=0,
        api_key=settings.groq_api_key,
    )


def get_fast_llm() -> ChatGroq:
    """
    Faster/cheaper model.

    Primarily used for the input guardrail.
    """

    settings = get_settings()
    return ChatGroq(
        model=settings.groq_fast_model,
        temperature=0,
        api_key=settings.groq_api_key,
    )
