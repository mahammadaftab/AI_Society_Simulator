"""
CivicAI Reward System

Implements the OpenEnv Rubric pattern for a rich, hard-to-game reward signal.
"""

from __future__ import annotations
from typing import Protocol

from civicai.models import Action, Reward, SocietyState, RubricResult

class Rubric(Protocol):
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult: ...

class EconomicStabilityRubric:
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult:
        # Hard to game: penalize high inflation heavily, even if GDP/employment are good
        inf_penalty = max(0.0, abs(state.inflation - 0.04) / 0.10)
        inf_score = max(0.0, 1.0 - inf_penalty)
        emp_score = state.employment_rate
        gdp_score = min(1.0, max(0.0, (state.gdp_growth + 0.05) / 0.10))
        
        score = 0.4 * inf_score + 0.4 * emp_score + 0.2 * gdp_score
        
        # Severe penalty if hyperinflation
        if state.inflation > 0.20:
            score *= 0.5
            
        return RubricResult(
            score=round(score, 4),
            weight=0.25,
            reasoning="Evaluates economic health, penalizing hyperinflation despite growth.",
            metrics_used={"inflation": round(state.inflation, 4), "employment": round(state.employment_rate, 4), "gdp_growth": round(state.gdp_growth, 4)}
        )

class PublicHealthRubric:
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult:
        score = max(0.0, state.health_index - 0.5 * state.infection_rate)
        return RubricResult(
            score=round(score, 4),
            weight=0.25,
            reasoning="Measures population health capacity vs active infection rate.",
            metrics_used={"health_index": round(state.health_index, 4), "infection_rate": round(state.infection_rate, 4)}
        )

class SocialCohesionRubric:
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult:
        # Hard to game: check wealth inequality. Pure satisfaction isn't enough if inequality is huge.
        ineq_penalty = state.emergent.wealth_inequality * 0.5
        score = max(0.0, state.public_satisfaction - ineq_penalty)
        return RubricResult(
            score=round(score, 4),
            weight=0.20,
            reasoning="Balances raw public satisfaction against structural wealth inequality.",
            metrics_used={"satisfaction": round(state.public_satisfaction, 4), "wealth_inequality": round(state.emergent.wealth_inequality, 4)}
        )

class SustainabilityRubric:
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult:
        # Hard to game: penalize deficit spending.
        budget_score = min(1.0, max(0.0, state.budget_balance + 0.5))
        res = (state.food_reserves + state.energy_reserves + state.medical_supplies + state.infrastructure) / 4.0
        score = 0.4 * budget_score + 0.6 * res
        return RubricResult(
            score=round(score, 4),
            weight=0.15,
            reasoning="Checks if the society is borrowing from the future (deficit/resource drain).",
            metrics_used={"budget_balance": round(state.budget_balance, 4), "avg_resources": round(res, 4)}
        )

class CrimeControlRubric:
    def evaluate(self, state: SocietyState, action: Action) -> RubricResult:
        score = max(0.0, 1.0 - state.crime_rate * 2.5)
        return RubricResult(
            score=round(score, 4),
            weight=0.15,
            reasoning="Evaluates internal security and crime levels.",
            metrics_used={"crime_rate": round(state.crime_rate, 4)}
        )

def _compute_penalties(s: SocietyState, a: Action) -> dict[str, float]:
    p: dict[str, float] = {}
    
    # Smooth penalty for deficit
    if s.budget_balance < 0.0:
        p["budget_deficit"] = round(max(-0.5, s.budget_balance * 1.5), 4)
        
    # Smooth penalty for low satisfaction
    if s.public_satisfaction < 0.30:
        p["satisfaction_collapse"] = round(-0.5 * (0.30 - s.public_satisfaction) / 0.30, 4)
        
    if s.gdp < 100.0:
        p["gdp_collapse"] = -0.5
        
    if len(s.action_history) >= 5:
        recent = s.action_history[-5:]
        if all(
            r.get("tax_rate") == recent[0].get("tax_rate") and
            r.get("healthcare_budget") == recent[0].get("healthcare_budget")
            for r in recent[1:]
        ):
            p["action_repetition"] = -0.1
    return p

def compute_reward(state: SocietyState, action: Action) -> Reward:
    rubrics: dict[str, Rubric] = {
        "economic": EconomicStabilityRubric(),
        "health": PublicHealthRubric(),
        "social": SocialCohesionRubric(),
        "sustainability": SustainabilityRubric(),
        "crime": CrimeControlRubric(),
    }
    
    results: dict[str, RubricResult] = {}
    base_score = 0.0
    
    for name, rubric in rubrics.items():
        res = rubric.evaluate(state, action)
        results[name] = res
        base_score += res.score * res.weight
        
    penalties = _compute_penalties(state, action)
    total_penalty = sum(penalties.values())
    final_score = max(0.0, min(1.0, base_score + total_penalty))
    
    return Reward(
        score=round(final_score, 4),
        rubrics=results,
        penalties={k: round(v, 4) for k, v in penalties.items()}
    )
