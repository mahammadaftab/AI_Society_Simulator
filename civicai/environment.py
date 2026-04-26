"""
CivicAI Core Environment

OpenEnv-compliant environment with reset/step/state API.
Episode length: 50 turns (each = 1 simulated quarter).
"""

from __future__ import annotations
from typing import Any

from civicai.models import Action, Observation, SocietyState
from civicai.simulation import simulate_step
from civicai.reward import compute_reward
from civicai.tasks import get_task, create_initial_state, check_success
from civicai.emergent import EmergentTracker


class CivicAIEnv:
    """Multi-agent society decision-making environment."""

    def __init__(self) -> None:
        self._state: SocietyState | None = None
        self._task_id: str = "stabilize_economy"
        self._max_steps: int = 50
        self._tracker: EmergentTracker = EmergentTracker()

    # ----- OpenEnv API -----

    def reset(self, task_id: str = "stabilize_economy", max_steps: int | None = None) -> Observation:
        """Initialize society state for the given task."""
        task = get_task(task_id)
        self._task_id = task_id
        self._max_steps = max_steps if max_steps is not None else task.max_steps
        self._state = create_initial_state(task_id)
        self._tracker = EmergentTracker()
        self._tracker.record(self._state)
        return self._observe()

    def step(self, action: Action) -> tuple[Observation, float, bool, dict[str, Any]]:
        """Apply policy action, advance simulation, return results."""
        if self._state is None:
            raise RuntimeError("Environment not initialized. Call reset() first.")

        # Simulate
        self._state = simulate_step(self._state, action)

        # Track emergent behavior
        self._tracker.record(self._state)

        # Compute reward
        task = get_task(self._task_id)
        reward = compute_reward(self._state, action)
        self._state.reward_history.append(reward.score)

        # Check termination
        done = False
        info: dict[str, Any] = {
            "reward_rubrics": reward.model_dump()["rubrics"],
            "penalties": reward.penalties,
            "emergent": self._state.emergent.model_dump(),
        }

        # Max steps reached
        if self._state.turn >= self._max_steps:
            done = True
            info["termination_reason"] = "max_steps"

        # Catastrophic failure
        if self._state.public_satisfaction < 0.05:
            done = True
            info["termination_reason"] = "satisfaction_collapse"
        if self._state.gdp < 30.0:
            done = True
            info["termination_reason"] = "gdp_collapse"
        if self._state.employment_rate < 0.30:
            done = True
            info["termination_reason"] = "mass_unemployment"

        # Success check
        success, criteria_results = check_success(self._state, self._task_id)
        info["success_criteria"] = criteria_results
        info["task_success"] = success

        if done:
            info["emergent_summary"] = self._tracker.get_summary()

        return self._observe(), reward.score, done, info

    def state(self) -> dict[str, Any]:
        """Return full internal state."""
        if self._state is None:
            return {}
        return self._state.model_dump()

    def close(self) -> None:
        """Clean up resources."""
        pass

    def seed(self, seed: int | None = None) -> None:
        """Set seed for environment randomness."""
        import random
        if seed is not None:
            random.seed(seed)

    # ----- Helpers -----

    def _observe(self) -> Observation:
        s = self._state
        return Observation(
            turn=s.turn,
            population=s.population,
            employment_rate=round(s.employment_rate, 4),
            inflation=round(s.inflation, 4),
            public_satisfaction=round(s.public_satisfaction, 4),
            health_index=round(s.health_index, 4),
            crime_rate=round(s.crime_rate, 4),
            gdp=round(s.gdp, 2),
            budget_balance=round(s.budget_balance, 4),
            resources={
                "food": round(s.food_reserves, 3),
                "energy": round(s.energy_reserves, 3),
                "medical": round(s.medical_supplies, 3),
                "infrastructure": round(s.infrastructure, 3),
            },
            active_events=list(s.active_events),
            task_id=s.task_id,
        )

    @property
    def current_state(self) -> SocietyState | None:
        return self._state

    @property
    def tracker(self) -> EmergentTracker:
        return self._tracker
