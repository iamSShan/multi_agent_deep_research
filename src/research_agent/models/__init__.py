"""
Without __init__.py, we might have to write:

`from schemas.schemas import Evidence`
But as we wrote the code below in __init__.py, we can write:

`from schemas import Evidence`

schemas/
   │
   ├── __init__.py
   │       ↓
   │   exposes selected classes
   │
   └── schemas.py
           ↓
       actual classes
"""

from .schemas import (
    CriticResult,
    Evidence,
    FactCheckClaim,
    FactCheckResult,
    GuardrailDecision,
    HITLDecision,
    ResearchPlan,
    ResearchResult,
    ResearchTask,
    SupervisorDecision,
)

# __all__ says: These are the public things that this package intends to expose
__all__ = [
    "CriticResult",
    "Evidence",
    "FactCheckClaim",
    "FactCheckResult",
    "GuardrailDecision",
    "HITLDecision",
    "ResearchPlan",
    "ResearchResult",
    "ResearchTask",
    "SupervisorDecision",
]
