"""
⚖ Ethics Agent

Evaluates policies for fairness. Monitors wealth inequality (Gini),
checks for discriminatory subsidies, flags ethical concerns.
"""

from __future__ import annotations
from civicai.models import Observation, AgentMessage, Vote


class EthicsAgent:
    """Oversight agent ensuring policy fairness and equity."""

    name = "EthicsAgent"
    role = "⚖ Ethics Agent"

    def __init__(self) -> None:
        self.inequality_alerts: int = 0

    def analyze(self, obs: Observation, gini: float = 0.3, unrest: float = 0.1) -> AgentMessage:
        assessment = self._assess_ethics(obs, gini, unrest)
        vote = self._decide_vote(obs, gini)

        return AgentMessage(
            agent_name=self.name,
            agent_role=self.role,
            proposal=assessment["recommendation"],
            reasoning=assessment["concerns"],
            vote=vote,
        )

    def _assess_ethics(self, obs: Observation, gini: float, unrest: float) -> dict[str, str]:
        concerns = []
        recommendations = []

        # Inequality
        if gini > 0.6:
            self.inequality_alerts += 1
            concerns.append(f"CRITICAL: Wealth inequality (Gini: {gini:.2f}) at dangerous levels")
            recommendations.append("Implement progressive taxation and social programs")
        elif gini > 0.45:
            concerns.append(f"Rising inequality (Gini: {gini:.2f}) needs attention")
            recommendations.append("Consider education investment to reduce inequality")

        # Healthcare access
        if obs.health_index < 0.45:
            concerns.append("Healthcare crisis violates right to health")
            recommendations.append("Healthcare budget must be increased — ethical imperative")

        # Crime & safety
        if obs.crime_rate > 0.20:
            concerns.append("Citizens' safety not being guaranteed")

        # Employment
        if obs.employment_rate < 0.65:
            concerns.append("Mass unemployment creating humanitarian crisis")
            recommendations.append("Job creation must be prioritized over fiscal austerity")

        # Social unrest
        if unrest > 0.5:
            concerns.append(f"Social unrest index at {unrest:.2f} — governance legitimacy at risk")
            recommendations.append("Address root causes of unrest, not symptoms")

        # Budget allocation fairness
        if obs.resources.get("food", 1) < 0.3:
            concerns.append("Food security crisis — basic needs not met")
            recommendations.append("Emergency food subsidies required")

        return {
            "concerns": ". ".join(concerns) or "No major ethical concerns identified",
            "recommendation": ". ".join(recommendations) or "Policies appear balanced and fair",
        }

    def _decide_vote(self, obs: Observation, gini: float) -> Vote:
        ethical_violations = 0
        if gini > 0.65:
            ethical_violations += 1
        if obs.health_index < 0.35:
            ethical_violations += 1
        if obs.employment_rate < 0.55:
            ethical_violations += 1
        if obs.crime_rate > 0.25:
            ethical_violations += 1

        if ethical_violations >= 2:
            return Vote.REJECT
        if ethical_violations == 1:
            return Vote.ABSTAIN
        return Vote.APPROVE
