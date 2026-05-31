from __future__ import annotations

from dataclasses import dataclass

from .content import ANALYST_STEPS, SCIENTIST_STEPS, LearningStep, learning_step


@dataclass(frozen=True)
class WorkflowState:
    name: str
    steps: list[str]
    current_step: str
    index: int
    progress: float
    learning: LearningStep


def build_workflow(name: str, current_step: str, action: str = "analysis") -> WorkflowState:
    steps = ANALYST_STEPS if name == "analyst" else SCIENTIST_STEPS
    index = steps.index(current_step)
    return WorkflowState(
        name=name,
        steps=steps,
        current_step=current_step,
        index=index,
        progress=(index + 1) / len(steps),
        learning=learning_step(current_step, index, steps, action),
    )


def deployment_checklist() -> list[dict[str, str]]:
    return [
        {"area": "Data contract", "status": "Required", "reason": "Production models need stable input schemas."},
        {"area": "Metric monitoring", "status": "Required", "reason": "Teams must detect performance drift and data drift."},
        {"area": "Explainability", "status": "Required", "reason": "Stakeholders need interpretable reasons for decisions."},
        {"area": "Rollback plan", "status": "Required", "reason": "Bad model releases must be reversible."},
        {"area": "Security review", "status": "Required", "reason": "Sensitive data, secrets, and access paths must be protected."},
    ]
