"""
🗣 Agent Debate System — Killer Feature

Agents propose, counter-argue, and vote on policies before execution.
Produces a debate transcript for the dashboard.
"""

from __future__ import annotations
from civicai.models import (
    Action, Observation, AgentMessage, DebateRound, Vote, SubsidyPolicy,
)
from agents.policy_agent import PolicyAgent
from agents.economic_agent import EconomicAgent
from agents.citizen_agent import CitizenAgent
from agents.ethics_agent import EthicsAgent


class DebateSystem:
    """Facilitates structured debate between agents before policy execution."""

    def __init__(self) -> None:
        self.policy = PolicyAgent()
        self.economic = EconomicAgent()
        self.citizen = CitizenAgent()
        self.ethics = EthicsAgent()
        self.debate_history: list[DebateRound] = []

    def debate_and_decide(
        self, obs: Observation, gini: float = 0.3, unrest: float = 0.1
    ) -> tuple[Action, DebateRound]:
        """Run a full debate round and produce a consensus action."""

        # Phase 1: Each agent analyzes independently
        policy_msg = self.policy.analyze(obs)
        econ_msg = self.economic.analyze(obs)
        citizen_msg = self.citizen.analyze(obs)
        ethics_msg = self.ethics.analyze(obs, gini=gini, unrest=unrest)

        messages = [policy_msg, econ_msg, citizen_msg, ethics_msg]

        # Phase 2: Vote counting
        votes = {"approve": 0, "reject": 0, "abstain": 0}
        for msg in messages:
            votes[msg.vote.value] += 1

        # Phase 3: Synthesize action based on consensus
        base_action = self.policy.propose_action(obs)

        if votes["reject"] >= 2:
            # Major disagreement — apply conservative adjustments
            base_action = self._apply_compromise(base_action, obs, messages)

        # Phase 4: Build debate round
        consensus = votes["approve"] / max(1, sum(votes.values()))
        decision_rationale = self._build_rationale(messages, votes, consensus)

        debate_round = DebateRound(
            turn=obs.turn,
            messages=messages,
            final_decision=decision_rationale,
            consensus_score=round(consensus, 2),
        )
        self.debate_history.append(debate_round)

        return base_action, debate_round

    def _apply_compromise(
        self, action: Action, obs: Observation, messages: list[AgentMessage]
    ) -> Action:
        """Adjust action when agents significantly disagree."""
        # Find rejection reasons and moderate the policy
        tax = action.tax_rate
        hc = action.healthcare_budget
        edu = action.education_budget
        police = action.police_budget

        for msg in messages:
            if msg.vote == Vote.REJECT:
                if msg.agent_name == "EconomicAgent":
                    # Economic concerns — reduce spending
                    tax = max(0.15, tax - 0.05)
                    hc = max(0.10, hc - 0.03)
                elif msg.agent_name == "CitizenAgent":
                    # Citizen unrest — reduce tax burden
                    tax = max(0.15, tax - 0.05)
                    police = min(0.20, police + 0.03)
                elif msg.agent_name == "EthicsAgent":
                    # Ethics concerns — increase social spending
                    hc = min(0.40, hc + 0.05)
                    edu = min(0.25, edu + 0.03)

        return Action(
            tax_rate=round(tax, 2),
            healthcare_budget=round(hc, 2),
            education_budget=round(edu, 2),
            police_budget=round(police, 2),
            subsidy_policy=action.subsidy_policy,
            emergency_response=action.emergency_response,
        )

    def _build_rationale(
        self, messages: list[AgentMessage], votes: dict[str, int], consensus: float
    ) -> str:
        parts = []
        for msg in messages:
            emoji_vote = {"approve": "✅", "reject": "❌", "abstain": "⚪"}
            parts.append(
                f"{msg.agent_role}: {msg.proposal} "
                f"[{emoji_vote.get(msg.vote.value, '?')} {msg.vote.value.upper()}]"
            )

        verdict = "CONSENSUS" if consensus >= 0.75 else "COMPROMISE" if consensus >= 0.5 else "CONTESTED"
        parts.append(f"\n→ Decision: {verdict} (consensus: {consensus:.0%})")

        return "\n".join(parts)

    def get_latest_debate(self) -> DebateRound | None:
        return self.debate_history[-1] if self.debate_history else None
