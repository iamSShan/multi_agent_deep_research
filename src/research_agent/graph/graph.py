from contextlib import asynccontextmanager
from langgraph.checkpoint.postgres.aio import (
    AsyncPostgresSaver,
)
from langgraph.graph import (
    END,
    START,
    StateGraph,
)
from langgraph.store.postgres.aio import (
    AsyncPostgresStore,
)

from ..config import get_settings
from .nodes import (
    critic,
    fact_checker,
    human_review,
    input_guardrail,
    load_memory,
    planner,
    prepare_research_again,
    research_worker,
    store_memory,
    supervisor,
    synthesizer,
)
from .routing import (
    create_research_tasks,
    critic_router,
    guardrail_router,
    hitl_router,
)
from .state import ResearchState


class GraphRuntime:
    """
    Owns the long-lived PostgreSQL-backed LangGraph resources.

    We keep both:

    1. checkpointer
       Short-term/workflow memory.

    2. store
       Long-term memory.

    Both use PostgreSQL.
    """

    def __init__(self):
        self.settings = get_settings()
        self.checkpointer = None
        self.store = None
        self.graph = None
        self._checkpointer_context = None
        self._store_context = None

    async def start(self):
        """
        Initialize database-backed persistence.
        """

        # Long-term memory store
        self._store_context = AsyncPostgresStore.from_conn_string(
            self.settings.database_url
        )

        self.store = await self._store_context.__aenter__()

        # LangGraph checkpoint store
        self._checkpointer_context = AsyncPostgresSaver.from_conn_string(
            self.settings.database_url
        )

        self.checkpointer = await self._checkpointer_context.__aenter__()

        # Initialize database schemas.
        # These should normally only need to run during the first deployment.
        await self.store.setup()
        await self.checkpointer.setup()

        # Build graph
        builder = StateGraph(ResearchState)

        # Nodes
        builder.add_node(
            "guardrail",
            input_guardrail,
        )

        builder.add_node(
            "memory",
            load_memory,
        )

        builder.add_node(
            "supervisor",
            supervisor,
        )

        builder.add_node(
            "planner",
            planner,
        )

        builder.add_node(
            "research_worker",
            research_worker,
        )

        builder.add_node(
            "fact_checker",
            fact_checker,
        )

        builder.add_node(
            "critic",
            critic,
        )

        builder.add_node(
            "research_again",
            prepare_research_again,
        )

        builder.add_node(
            "synthesizer",
            synthesizer,
        )

        builder.add_node(
            "human_review",
            human_review,
        )

        builder.add_node(
            "store_memory",
            store_memory,
        )

        # START
        builder.add_edge(
            START,
            "guardrail",
        )

        # Guardrail
        builder.add_conditional_edges(
            "guardrail",
            guardrail_router,
            {
                "blocked": END,
                "memory": "memory",
            },
        )

        # Memory -> Supervisor
        builder.add_edge(
            "memory",
            "supervisor",
        )

        # Supervisor -> Planner
        builder.add_edge(
            "supervisor",
            "planner",
        )

        # Planner -> dynamic parallel workers
        builder.add_conditional_edges(
            "planner",
            create_research_tasks,
            ["research_worker"],
        )

        # Worker -> Fact checker
        # LangGraph waits for the fan-out workers to finish
        # before continuing through this shared edge.
        builder.add_edge(
            "research_worker",
            "fact_checker",
        )

        # Fact checker -> Critic
        builder.add_edge(
            "fact_checker",
            "critic",
        )

        # Critic -> research loop OR synthesis
        builder.add_conditional_edges(
            "critic",
            critic_router,
            {
                "research_again": "research_again",
                "synthesizer": "synthesizer",
            },
        )

        # Research again -> Supervisor
        # Supervisor gets to reconsider which agents are needed.
        builder.add_edge(
            "research_again",
            "supervisor",
        )

        # Synthesis -> HITL
        builder.add_edge(
            "synthesizer",
            "human_review",
        )

        # HITL routing
        builder.add_conditional_edges(
            "human_review",
            hitl_router,
            {
                "store_memory": "store_memory",
                # Revision returns to supervisor.
                "revise": "supervisor",
                # Rejected reports simply terminate.
                "rejected": END,
            },
        )

        # Store approved research -> END
        builder.add_edge(
            "store_memory",
            END,
        )

        # Compile with BOTH forms of persistence.
        self.graph = builder.compile(
            checkpointer=self.checkpointer,
            store=self.store,
        )

    async def stop(self):
        """
        Cleanly close PostgreSQL resources.
        """

        if self._checkpointer_context:
            await self._checkpointer_context.__aexit__(
                None,
                None,
                None,
            )

        if self._store_context:
            await self._store_context.__aexit__(
                None,
                None,
                None,
            )


runtime = GraphRuntime()
