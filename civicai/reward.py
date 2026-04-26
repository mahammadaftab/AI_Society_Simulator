"""
CivicAI Reward System

Weighted, hard-to-game reward function with task-specific overrides and penalties.
"""

from __future__ import annotations
from civicai.models import Action, Reward, SocietyState

DEFAULT_WEIGHTS = {
    "economic": 0.25, "health": 0.25, "satisfaction": 0.20,
    "crime_control": 0.15, "resource_efficiency": 0.15,
}

def _economic_score(s: SocietyState) -> float:
    inf = max(0.0, 1.0 - abs(s.inflation - 0.04) / 0.10)
    emp = s.employment_rate
    gdp = min(1.0, max(0.0, (s.gdp_growth + 0.05) / 0.10))
    return 0.4 * inf + 0.4 * emp + 0.2 * gdp

def _health_score(s: SocietyState) -> float:
    return max(0.0, s.health_index - 0.5 * s.infection_rate)

def _satisfaction_score(s: SocietyState) -> float:
    return s.public_satisfaction

def _crime_control_score(s: SocietyState) -> float:
    return max(0.0, 1.0 - s.crime_rate * 2.5)

def _resource_efficiency_score(s: SocietyState) -> float:
    budget = min(1.0, max(0.0, s.budget_balance + 0.5))
    res = (s.food_reserves + s.energy_reserves + s.medical_supplies + s.infrastructure) / 4.0
    return 0.4 * budget + 0.6 * res

def _compute_penalties(s: SocietyState, a: Action) -> dict[str, float]:
    p: dict[str, float] = {}
    if s.budget_balance < -0.20:
        p["budget_deficit"] = -0.3
    if s.public_satisfaction < 0.15:
        p["satisfaction_collapse"] = -0.2
    if s.gdp < 50.0:
        p["gdp_collapse"] = -0.5
    if s.inflation > 0.20:
        p["hyperinflation"] = -0.2
    if s.employment_rate < 0.50:
        p["mass_unemployment"] = -0.3
    if len(s.action_history) >= 5:
        recent = s.action_history[-5:]
        if all(
            r.get("tax_rate") == recent[0].get("tax_rate") and
            r.get("healthcare_budget") == recent[0].get("healthcare_budget")
            for r in recent[1:]
        ):
            p["action_repetition"] = -0.1
    if s.emergent.wealth_inequality > 0.7:
        p["extreme_inequality"] = -0.15
    return p

def compute_reward(
    state: SocietyState, action: Action,
    weights: dict[str, float] | None = None,
) -> Reward:
    w = weights or DEFAULT_WEIGHTS
    breakdown = {
        "economic": _economic_score(state),
        "health": _health_score(state),
        "satisfaction": _satisfaction_score(state),
        "crime_control": _crime_control_score(state),
        "resource_efficiency": _resource_efficiency_score(state),
    }
    base_score = sum(w.get(k, 0.0) * v for k, v in breakdown.items())
    penalties = _compute_penalties(state, action)
    total_penalty = sum(penalties.values())
    final_score = max(0.0, min(1.0, base_score + total_penalty))
    return Reward(
        score=round(final_score, 4),
        breakdown={k: round(v, 4) for k, v in breakdown.items()},
        penalties={k: round(v, 4) for k, v in penalties.items()},
    )
