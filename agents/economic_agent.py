"""
📊 Economic Analyst Agent

Analyzes GDP trends, inflation, employment projections.
Provides economic impact assessment of proposed policies.
"""

from __future__ import annotations
from civicai.models import Observation, AgentMessage, Vote


class EconomicAgent:
    """Analyzes economic indicators and advises on fiscal policy."""

    name = "EconomicAgent"
    role = "📊 Economic Analyst"

    def __init__(self) -> None:
        self.gdp_history: list[float] = []
        self.inflation_history: list[float] = []

    def analyze(self, obs: Observation) -> AgentMessage:
        self.gdp_history.append(obs.gdp)
        self.inflation_history.append(obs.inflation)

        assessment = self._assess_economy(obs)
        vote = self._decide_vote(obs)

        return AgentMessage(
            agent_name=self.name,
            agent_role=self.role,
            proposal=assessment["recommendation"],
            reasoning=assessment["analysis"],
            vote=vote,
        )

    def _assess_economy(self, obs: Observation) -> dict[str, str]:
        analysis_parts = []
        recommendation_parts = []

        # GDP trend
        if len(self.gdp_history) >= 3:
            recent = self.gdp_history[-3:]
            trend = recent[-1] - recent[0]
            if trend < -10:
                analysis_parts.append(f"GDP declining sharply (Δ{trend:.1f}B)")
                recommendation_parts.append("Reduce taxes to stimulate growth")
            elif trend > 10:
                analysis_parts.append(f"GDP growing steadily (+{trend:.1f}B)")
        else:
            analysis_parts.append(f"GDP at {obs.gdp:.1f}B")

        # Inflation
        if obs.inflation > 0.08:
            analysis_parts.append(f"ALERT: Inflation at {obs.inflation:.1%} — approaching dangerous levels")
            recommendation_parts.append("Reduce government spending immediately")
        elif obs.inflation < 0.02:
            analysis_parts.append("Deflation risk — economy stagnating")
            recommendation_parts.append("Increase spending to prevent deflation")

        # Employment
        if obs.employment_rate < 0.75:
            analysis_parts.append(f"Employment crisis at {obs.employment_rate:.1%}")
            recommendation_parts.append("Invest in education and industry subsidies")
        elif obs.employment_rate > 0.93:
            analysis_parts.append("Near full employment — watch for wage inflation")

        # Budget
        if obs.budget_balance < -0.15:
            analysis_parts.append(f"Budget deficit at {obs.budget_balance:.1%} of GDP")
            recommendation_parts.append("Increase revenue or cut spending")

        return {
            "analysis": ". ".join(analysis_parts) or "Economy stable",
            "recommendation": ". ".join(recommendation_parts) or "Maintain current fiscal policy",
        }

    def _decide_vote(self, obs: Observation) -> Vote:
        danger_signals = 0
        if obs.inflation > 0.10:
            danger_signals += 1
        if obs.employment_rate < 0.70:
            danger_signals += 1
        if obs.budget_balance < -0.20:
            danger_signals += 1

        if danger_signals >= 2:
            return Vote.REJECT  # Current approach not working
        return Vote.APPROVE
