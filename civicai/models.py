"""
CivicAI Pydantic Models

Typed data models for the OpenEnv API boundary.
Defines Observation, Action, Reward, SocietyState, and AgentMessage.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class SubsidyPolicy(str, Enum):
    NONE = "none"
    AGRICULTURE = "agriculture"
    INDUSTRY = "industry"
    TECHNOLOGY = "technology"


class TaskId(str, Enum):
    STABILIZE_ECONOMY = "stabilize_economy"
    MANAGE_PANDEMIC = "manage_pandemic"
    CONTROL_CRISIS = "control_crisis"


class Vote(str, Enum):
    APPROVE = "approve"
    REJECT = "reject"
    ABSTAIN = "abstain"


# ---------------------------------------------------------------------------
# Core Environment Models
# ---------------------------------------------------------------------------

class Action(BaseModel):
    """Policy action taken by the governing agent each turn."""
    tax_rate: float = Field(
        default=0.25, ge=0.0, le=1.0,
        description="Tax rate as fraction of GDP (0–1)"
    )
    healthcare_budget: float = Field(
        default=0.20, ge=0.0, le=1.0,
        description="Fraction of budget allocated to healthcare"
    )
    education_budget: float = Field(
        default=0.15, ge=0.0, le=1.0,
        description="Fraction of budget allocated to education"
    )
    police_budget: float = Field(
        default=0.10, ge=0.0, le=1.0,
        description="Fraction of budget allocated to policing"
    )
    subsidy_policy: SubsidyPolicy = Field(
        default=SubsidyPolicy.NONE,
        description="Active subsidy sector"
    )
    emergency_response: Optional[str] = Field(
        default=None,
        description="Optional emergency action (e.g. 'lockdown', 'stimulus')"
    )


class Observation(BaseModel):
    """Observable state returned to the agent each turn."""
    turn: int = Field(description="Current turn number (0-indexed)")
    population: int = Field(description="Total population")
    employment_rate: float = Field(description="Employment rate 0–1")
    inflation: float = Field(description="Annual inflation rate (e.g. 0.04 = 4%)")
    public_satisfaction: float = Field(description="Public satisfaction 0–1")
    health_index: float = Field(description="Public health index 0–1")
    crime_rate: float = Field(description="Crime rate 0–1 (lower is better)")
    gdp: float = Field(description="Gross domestic product (billions)")
    budget_balance: float = Field(description="Government budget surplus/deficit ratio")
    resources: dict[str, float] = Field(
        default_factory=dict,
        description="Available resource pools"
    )
    active_events: list[str] = Field(
        default_factory=list,
        description="Currently active random events"
    )
    task_id: str = Field(default="stabilize_economy", description="Active task")


class RubricResult(BaseModel):
    """Result of a single rubric evaluation."""
    score: float = Field(description="Score between 0 and 1")
    weight: float = Field(description="Weight of this rubric in the total score")
    reasoning: str = Field(description="Qualitative explanation of the score")
    metrics_used: dict[str, float] = Field(default_factory=dict, description="Key metrics used to calculate this score")


class Reward(BaseModel):
    """Structured reward with component breakdown."""
    score: float = Field(description="Total weighted reward 0–1")
    rubrics: dict[str, RubricResult] = Field(
        default_factory=dict,
        description="Detailed rubric evaluations (OpenEnv format)"
    )
    penalties: dict[str, float] = Field(
        default_factory=dict,
        description="Applied penalties and their values"
    )


# ---------------------------------------------------------------------------
# Internal State
# ---------------------------------------------------------------------------

class EmergentMetrics(BaseModel):
    """Tracked emergent behavior indicators."""
    wealth_inequality: float = Field(default=0.3, description="Gini coefficient 0–1")
    social_unrest: float = Field(default=0.1, description="Unrest index 0–1")
    cooperation_index: float = Field(default=0.7, description="Inter-sector cooperation 0–1")
    protest_probability: float = Field(default=0.05, description="Probability of protest 0–1")


class SocietyState(BaseModel):
    """Full internal state of the society simulation."""
    turn: int = 0
    task_id: str = "stabilize_economy"

    # Demographics
    population: int = 10_000_000
    birth_rate: float = 0.012
    death_rate: float = 0.008

    # Economy — defaults mirror stabilize_economy task (mild recession scenario)
    gdp: float = 450.0  # billions
    gdp_growth: float = -0.01
    inflation: float = 0.07
    employment_rate: float = 0.82
    tax_revenue: float = 0.0
    government_budget: float = 100.0
    budget_balance: float = 0.0

    # Social
    public_satisfaction: float = 0.55
    health_index: float = 0.72
    crime_rate: float = 0.10
    education_quality: float = 0.60

    # Resources
    food_reserves: float = 0.80
    energy_reserves: float = 0.75
    medical_supplies: float = 0.70
    infrastructure: float = 0.65

    # Pandemic
    infection_rate: float = 0.0
    is_lockdown: bool = False

    # Policy memory
    current_tax_rate: float = 0.25
    current_healthcare_budget: float = 0.20
    current_education_budget: float = 0.15
    current_police_budget: float = 0.10
    current_subsidy: str = "none"

    # History
    action_history: list[dict[str, Any]] = Field(default_factory=list)
    event_history: list[dict[str, Any]] = Field(default_factory=list)
    reward_history: list[float] = Field(default_factory=list)
    active_events: list[str] = Field(default_factory=list)

    # Emergent
    emergent: EmergentMetrics = Field(default_factory=EmergentMetrics)

    # Debate log
    debate_log: list[dict[str, Any]] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Multi-Agent Models
# ---------------------------------------------------------------------------

class AgentMessage(BaseModel):
    """A single message in the multi-agent debate."""
    agent_name: str = Field(description="Name of the agent (e.g. 'PolicyAgent')")
    agent_role: str = Field(description="Role emoji + title (e.g. '🏛 Policy Agent')")
    proposal: str = Field(description="What the agent proposes")
    reasoning: str = Field(description="Why the agent proposes this")
    vote: Vote = Field(default=Vote.ABSTAIN, description="Vote on current proposal")


class DebateRound(BaseModel):
    """A complete debate round between agents."""
    turn: int = Field(description="Environment turn this debate occurred")
    messages: list[AgentMessage] = Field(default_factory=list)
    final_decision: str = Field(default="", description="Synthesized final action rationale")
    consensus_score: float = Field(default=0.0, description="How much agents agreed 0–1")


class EpisodeMetrics(BaseModel):
    """Metrics for a complete episode run."""
    task_id: str
    total_reward: float
    avg_reward: float
    total_steps: int
    final_observation: Optional[Observation] = None
    reward_curve: list[float] = Field(default_factory=list)
    emergent_summary: Optional[EmergentMetrics] = None
    debate_highlights: list[DebateRound] = Field(default_factory=list)
