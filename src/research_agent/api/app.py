from contextlib import asynccontextmanager
from fastapi import FastAPI
from .routes import router
from ..graph import runtime


@asynccontextmanager
async def lifespan(
    app: FastAPI,
):
    """
    Application lifecycle.

    Startup:
        initialize PostgreSQL-backed memory/checkpointing.

    Shutdown:
        close database connections.
    """

    await runtime.start()
    yield
    await runtime.stop()


app = FastAPI(
    title="Deep Research Agent",
    description=(
        "Multi-agent research system using " "LangGraph, Groq, FastMCP and LangSmith."
    ),
    version="0.1.0",
    lifespan=lifespan,
)


app.include_router(
    router,
)


@app.get("/health")
async def health():
    """
    Basic health check.
    """

    return {
        "status": "ok",
        "service": "deep-research-agent",
    }
