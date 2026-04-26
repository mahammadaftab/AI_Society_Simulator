"""
CivicAI Emergent Behavior Tracker

Track research-level insights: wealth inequality, social unrest,
cooperation, causal logging, and pattern detection.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from civicai.models import SocietyState


@dataclass
class CausalEvent:
    turn: int
    cause: str
    effect: str
    severity: str  # "low", "medium", "high", "critical"
    description: str


@dataclass
class EmergentTracker:
    """Tracks emergent behaviors across an episode."""
    gini_history: list[float] = field(default_factory=list)
    unrest_history: list[float] = field(default_factory=list)
    cooperation_history: list[float] = field(default_factory=list)
    causal_log: list[CausalEvent] = field(default_factory=list)
    patterns_detected: list[str] = field(default_factory=list)

    def record(self, state: SocietyState) -> None:
        em = state.emergent
        self.gini_history.append(em.wealth_inequality)
        self.unrest_history.append(em.social_unrest)
        self.cooperation_history.append(em.cooperation_index)
        self._detect_causal(state)
        self._detect_patterns()

    def _detect_causal(self, state: SocietyState) -> None:
        turn = state.turn
        if len(state.action_history) < 2:
            return
        last = state.action_history[-1]

        # High tax → economic collapse
        if last.get("tax_rate", 0) > 0.40 and state.gdp_growth < -0.03:
            self.causal_log.append(CausalEvent(
                turn=turn, cause=f"Tax rate set to {last['tax_rate']:.0%}",
                effect="GDP growth collapsed", severity="high",
                description=f"Agents caused economic slowdown when tax was set to {last['tax_rate']:.0%}"
            ))

        # Low healthcare → health crisis
        if last.get("healthcare_budget", 0) < 0.10 and state.health_index < 0.40:
            self.causal_log.append(CausalEvent(
                turn=turn, cause=f"Healthcare budget at {last['healthcare_budget']:.0%}",
                effect="Health index critical", severity="critical",
                description="Underfunded healthcare led to public health crisis"
            ))

        # High inequality → protests
        if state.emergent.wealth_inequality > 0.6 and state.emergent.social_unrest > 0.4:
            self.causal_log.append(CausalEvent(
                turn=turn, cause=f"Gini coefficient reached {state.emergent.wealth_inequality:.2f}",
                effect="Social unrest rising", severity="high",
                description="Wealth inequality fueling social instability"
            ))

        # Low police + high unemployment → crime spike
        if last.get("police_budget", 0) < 0.05 and state.crime_rate > 0.20:
            self.causal_log.append(CausalEvent(
                turn=turn, cause="Police budget nearly zero",
                effect=f"Crime rate spiked to {state.crime_rate:.0%}", severity="high",
                description="Defunded policing combined with unemployment drove crime surge"
            ))

    def _detect_patterns(self) -> None:
        if len(self.gini_history) < 10:
            return

        # Detect inequality spiral
        recent_gini = self.gini_history[-10:]
        if all(recent_gini[i] < recent_gini[i + 1] for i in range(len(recent_gini) - 1)):
            pattern = "Inequality Spiral: Gini coefficient rising for 10 consecutive turns"
            if pattern not in self.patterns_detected:
                self.patterns_detected.append(pattern)

        # Detect boom-bust cycle
        recent_unrest = self.unrest_history[-10:]
        direction_changes = sum(
            1 for i in range(1, len(recent_unrest) - 1)
            if (recent_unrest[i] - recent_unrest[i - 1]) * (recent_unrest[i + 1] - recent_unrest[i]) < 0
        )
        if direction_changes >= 4:
            pattern = "Boom-Bust Cycle: Social unrest oscillating rapidly"
            if pattern not in self.patterns_detected:
                self.patterns_detected.append(pattern)

        # Detect cooperation collapse
        recent_coop = self.cooperation_history[-5:]
        if all(c < 0.3 for c in recent_coop):
            pattern = "Cooperation Collapse: Inter-sector cooperation critically low"
            if pattern not in self.patterns_detected:
                self.patterns_detected.append(pattern)

    def get_summary(self) -> dict:
        return {
            "final_gini": self.gini_history[-1] if self.gini_history else 0,
            "max_unrest": max(self.unrest_history) if self.unrest_history else 0,
            "avg_cooperation": sum(self.cooperation_history) / len(self.cooperation_history) if self.cooperation_history else 0,
            "causal_events": len(self.causal_log),
            "patterns": self.patterns_detected,
            "key_insights": [e.description for e in self.causal_log[-5:]],
        }
