"""
Multi-Agent Orchestrator

Architecture: Planner → Policy Generator → Critic → Memory → Execution

Coordinates the full agent pipeline for each environment step.
"""

from __future__ import annotations
from typing import Any

from civicai.models import Action, Observation, DebateRound
from civicai.environment import CivicAIEnv
from agents.debate import DebateSystem


class Orchestrator:
    """Coordinates multi-agent decision-making for the CivicAI environment."""

    def __init__(self, env: CivicAIEnv) -> None:
        self.env = env
        self.debate_system = DebateSystem()
        self.step_log: list[dict[str, Any]] = []

    def reset(self, task_id: str = "stabilize_economy") -> Observation:
        """Reset environment and agent state."""
        self.debate_system = DebateSystem()
        self.step_log = []
        return self.env.reset(task_id)

    def run_step(self, obs: Observation) -> tuple[Observation, float, bool, dict[str, Any]]:
        """Execute one full planning → debate → action cycle."""
        state = self.env.current_state
        gini = state.emergent.wealth_inequality if state else 0.3
        unrest = state.emergent.social_unrest if state else 0.1

        # Multi-agent debate produces final action
        action, debate_round = self.debate_system.debate_and_decide(
            obs, gini=gini, unrest=unrest
        )

        # Execute action in environment
        new_obs, reward, done, info = self.env.step(action)

        # Store debate in environment state
        if self.env.current_state:
            self.env.current_state.debate_log.append(debate_round.model_dump())

        # Log step
        self.step_log.append({
            "turn": obs.turn,
            "action": action.model_dump(),
            "reward": reward,
            "debate_consensus": debate_round.consensus_score,
            "debate_decision": debate_round.final_decision,
        })

        info["debate"] = debate_round.model_dump()
        return new_obs, reward, done, info

    def run_episode(self, task_id: str = "stabilize_economy") -> dict[str, Any]:
        """Run a complete episode with multi-agent coordination."""
        obs = self.reset(task_id)
        total_reward = 0.0
        rewards = []

        for step in range(50):
            obs, reward, done, info = self.run_step(obs)
            total_reward += reward
            rewards.append(reward)

            if done:
                break

        return {
            "task_id": task_id,
            "total_reward": round(total_reward, 4),
            "avg_reward": round(total_reward / max(1, len(rewards)), 4),
            "steps": len(rewards),
            "reward_curve": rewards,
            "final_observation": obs.model_dump(),
            "emergent_summary": self.env.tracker.get_summary(),
            "debate_count": len(self.debate_system.debate_history),
            "step_log": self.step_log,
        }
