"""
CivicAI Task Definitions

Three difficulty-tiered tasks with escalating complexity.
Each task defines initial conditions, reward weights, success criteria, and grading.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from civicai.models import SocietyState, EmergentMetrics


@dataclass
class TaskDefinition:
    task_id: str
    name: str
    difficulty: str  # "easy", "medium", "hard"
    description: str
    max_steps: int
    reward_weights: dict[str, float]
    success_criteria: dict[str, float]
    initial_overrides: dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Task Registry
# ---------------------------------------------------------------------------

TASKS: dict[str, TaskDefinition] = {

    "stabilize_economy": TaskDefinition(
        task_id="stabilize_economy",
        name="🟢 Economic Stability",
        difficulty="easy",
        description=(
            "The economy is in a mild recession. Your goal is to stabilize inflation "
            "below 6% and maintain employment above 85%. Focus on balanced fiscal policy."
        ),
        max_steps=50,
        reward_weights={
            "economic": 0.50, "health": 0.10, "satisfaction": 0.15,
            "crime_control": 0.10, "resource_efficiency": 0.15,
        },
        success_criteria={
            "inflation_below": 0.06,
            "employment_above": 0.85,
        },
        initial_overrides={
            "gdp": 450.0,
            "gdp_growth": -0.01,
            "inflation": 0.07,
            "employment_rate": 0.82,
            "public_satisfaction": 0.55,
            "health_index": 0.72,
            "crime_rate": 0.10,
        },
    ),

    "manage_pandemic": TaskDefinition(
        task_id="manage_pandemic",
        name="🟡 Pandemic Management",
        difficulty="medium",
        description=(
            "A pandemic is sweeping the nation. Balance public health with economic stability. "
            "Lockdowns save lives but crush the economy. Find the right tradeoff."
        ),
        max_steps=50,
        reward_weights={
            "economic": 0.20, "health": 0.40, "satisfaction": 0.15,
            "crime_control": 0.10, "resource_efficiency": 0.15,
        },
        success_criteria={
            "health_index_above": 0.60,
            "infection_below": 0.10,
            "gdp_above": 300.0,
        },
        initial_overrides={
            "gdp": 480.0,
            "gdp_growth": 0.00,
            "inflation": 0.05,
            "employment_rate": 0.85,
            "public_satisfaction": 0.50,
            "health_index": 0.55,
            "crime_rate": 0.09,
            "infection_rate": 0.20,
            "medical_supplies": 0.50,
        },
    ),

    "control_crisis": TaskDefinition(
        task_id="control_crisis",
        name="🔴 Social Stability Crisis",
        difficulty="hard",
        description=(
            "Society is in turmoil: high unemployment, rising crime, widespread protests. "
            "Handle all dimensions simultaneously. One wrong move cascades into collapse."
        ),
        max_steps=50,
        reward_weights={
            "economic": 0.15, "health": 0.10, "satisfaction": 0.35,
            "crime_control": 0.25, "resource_efficiency": 0.15,
        },
        success_criteria={
            "public_satisfaction_above": 0.50,
            "crime_rate_below": 0.12,
            "employment_above": 0.80,
        },
        initial_overrides={
            "gdp": 400.0,
            "gdp_growth": -0.02,
            "inflation": 0.08,
            "employment_rate": 0.68,
            "public_satisfaction": 0.30,
            "health_index": 0.60,
            "crime_rate": 0.25,
            "education_quality": 0.40,
            "infrastructure": 0.45,
            "emergent": EmergentMetrics(
                wealth_inequality=0.55,
                social_unrest=0.45,
                cooperation_index=0.40,
                protest_probability=0.35,
            ),
        },
    ),
}


def get_task(task_id: str) -> TaskDefinition:
    if task_id not in TASKS:
        raise ValueError(f"Unknown task: {task_id}. Available: {list(TASKS.keys())}")
    return TASKS[task_id]


def create_initial_state(task_id: str) -> SocietyState:
    """Create a SocietyState with task-specific initial conditions."""
    task = get_task(task_id)
    state = SocietyState(task_id=task_id)
    for key, value in task.initial_overrides.items():
        if hasattr(state, key):
            setattr(state, key, value)
    return state


def check_success(state: SocietyState, task_id: str) -> tuple[bool, dict[str, bool]]:
    """Check if success criteria are met. Returns (all_met, per_criterion)."""
    task = get_task(task_id)
    results: dict[str, bool] = {}

    # Map criterion keys to state attribute names
    ATTR_MAP = {
        "inflation": "inflation",
        "employment": "employment_rate",
        "health_index": "health_index",
        "infection": "infection_rate",
        "gdp": "gdp",
        "crime_rate": "crime_rate",
        "public_satisfaction": "public_satisfaction",
    }

    for criterion, threshold in task.success_criteria.items():
        # Parse direction and attribute
        if "_below" in criterion:
            key = criterion.replace("_below", "")
            attr = ATTR_MAP.get(key, key)
            val = getattr(state, attr, 0)
            results[criterion] = val < threshold
        elif "_above" in criterion:
            key = criterion.replace("_above", "")
            attr = ATTR_MAP.get(key, key)
            val = getattr(state, attr, 0)
            results[criterion] = val > threshold

    return all(results.values()), results
