"""
🧑 Citizen Sentiment Agent

Models public opinion. Warns when policies may trigger
protests or satisfaction collapse.
"""

from __future__ import annotations
from civicai.models import Observation, AgentMessage, Vote


class CitizenAgent:
    """Models citizen sentiment and warns about public backlash."""

    name = "CitizenAgent"
    role = "🧑 Citizen Sentiment"

    def __init__(self) -> None:
        self.satisfaction_history: list[float] = []

    def analyze(self, obs: Observation) -> AgentMessage:
        self.satisfaction_history.append(obs.public_satisfaction)

        mood = self._assess_mood(obs)
        vote = self._decide_vote(obs)

        return AgentMessage(
            agent_name=self.name,
            agent_role=self.role,
            proposal=mood["warning"],
            reasoning=mood["sentiment"],
            vote=vote,
        )

    def _assess_mood(self, obs: Observation) -> dict[str, str]:
        sentiment_parts = []
        warning_parts = []

        # Satisfaction level
        if obs.public_satisfaction < 0.25:
            sentiment_parts.append("PUBLIC OUTRAGE — Citizens demanding change")
            warning_parts.append("Any tax increase or budget cut risks mass protests")
        elif obs.public_satisfaction < 0.40:
            sentiment_parts.append("Growing discontent among citizens")
            warning_parts.append("Prioritize visible improvements (healthcare, safety)")
        elif obs.public_satisfaction > 0.70:
            sentiment_parts.append("Citizens generally satisfied with governance")
        else:
            sentiment_parts.append(f"Public mood neutral (satisfaction: {obs.public_satisfaction:.0%})")

        # Satisfaction trend
        if len(self.satisfaction_history) >= 3:
            recent = self.satisfaction_history[-3:]
            if all(recent[i] > recent[i + 1] for i in range(len(recent) - 1)):
                warning_parts.append("TREND: Satisfaction declining for 3 consecutive turns")

        # Crime impact on sentiment
        if obs.crime_rate > 0.18:
            sentiment_parts.append("Citizens feel unsafe — crime is top concern")
            warning_parts.append("Increase policing or address root causes")

        # Health concerns
        if obs.health_index < 0.50:
            sentiment_parts.append("Healthcare quality is a major grievance")

        # Tax burden
        if "protest" in obs.active_events:
            sentiment_parts.append("Active protests in major cities")
            warning_parts.append("DO NOT raise taxes during active protests")

        return {
            "sentiment": ". ".join(sentiment_parts) or "No major citizen concerns",
            "warning": ". ".join(warning_parts) or "No urgent warnings",
        }

    def _decide_vote(self, obs: Observation) -> Vote:
        if obs.public_satisfaction < 0.20:
            return Vote.REJECT
        if obs.public_satisfaction < 0.35 and obs.crime_rate > 0.15:
            return Vote.REJECT
        return Vote.APPROVE
