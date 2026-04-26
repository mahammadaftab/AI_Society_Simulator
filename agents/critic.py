"""
CivicAI Critic Agent

Evaluates the Policy agent's proposed actions against historical stability metrics.
"""
from __future__ import annotations
from civicai.models import SocietyState, Action, AgentMessage, Vote

class CriticAgent:
    def __init__(self, name: str = "CriticAgent", role: str = "⚖️ Chief Critic"):
        self.name = name
        self.role = role

    def critique_action(self, state: SocietyState, proposed_action: Action) -> AgentMessage:
        """Evaluate the proposed action."""
        concerns = []
        
        # Simple safety bounds checking
        if proposed_action.tax_rate > 0.40:
            concerns.append("Tax rate is dangerously high. Risk of economic stagnation.")
        if proposed_action.healthcare_budget < 0.10 and state.infection_rate > 0.05:
            concerns.append("Healthcare budget too low during active infections.")
            
        vote = Vote.APPROVE if not concerns else Vote.REJECT
        reasoning = " | ".join(concerns) if concerns else "Action appears balanced and safe."
        
        return AgentMessage(
            agent_name=self.name,
            agent_role=self.role,
            proposal=f"Critique of Action: Tax {proposed_action.tax_rate:.0%}, Health {proposed_action.healthcare_budget:.0%}",
            reasoning=reasoning,
            vote=vote
        )
