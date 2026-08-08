from __future__ import annotations

from datetime import datetime
from typing import Any

from neraium_intelligence import StrictModel
from pydantic import Field


class PriceBehavior(StrictModel):
    close: float
    return_1m: float | None = None
    return_5m: float | None = None
    return_15m: float | None = None
    cumulative_session_return: float | None = None
    vwap: float | None = None
    distance_from_vwap: float | None = None
    vwap_relationship: str
    opening_range_position: str
    distance_from_opening_range_high: float | None = None
    distance_from_opening_range_low: float | None = None


class VolumeBehavior(StrictModel):
    volume: float
    relative_volume: float | None = None
    rolling_volume_ratio: float | None = None
    condition: str


class VolatilityBehavior(StrictModel):
    realized_volatility: float | None = None
    condition: str


class RelativeStrengthContext(StrictModel):
    spy_relative_performance: float | None = None
    qqq_relative_performance: float | None = None
    sector_symbol: str | None = None
    sector_relative_performance: float | None = None
    spy_return_5m: float | None = None
    qqq_return_5m: float | None = None
    sector_return_5m: float | None = None


class GapContext(StrictModel):
    gap_from_previous_close: float | None = None
    distance_from_previous_day_high: float | None = None
    distance_from_previous_day_low: float | None = None
    distance_from_previous_day_close: float | None = None


class PersistenceBehavior(StrictModel):
    directional_persistence_5m: float | None = None
    above_vwap_ratio_5m: float | None = None
    description: str


class MarketBehavioralState(StrictModel):
    symbol: str
    timestamp: datetime
    session_date: str
    minutes_since_open: int
    time_of_day: str
    price: PriceBehavior
    volume: VolumeBehavior
    volatility: VolatilityBehavior
    relative_strength: RelativeStrengthContext
    gap_context: GapContext
    persistence: PersistenceBehavior
    observed_behavior: list[str]
    relationship_changes: list[str]
    memory_features: dict[str, float | None]
    data_quality_issues: list[str] = Field(default_factory=list)
    source_is_synthetic: bool = False


class OutcomeWindow(StrictModel):
    window: str
    available: bool
    forward_return_complete: bool = False
    excursion_path_complete: bool = False
    path_observation_count: int = 0
    path_expected_observation_count: int = 0
    path_coverage: float | None = None
    forward_return: float | None = None
    maximum_favorable_movement: float | None = None
    maximum_adverse_movement: float | None = None
    vwap_lost: bool | None = None
    vwap_reclaimed: bool | None = None
    opening_range_high_broken: bool | None = None
    opening_range_low_broken: bool | None = None
    session_high_movement: float | None = None
    session_low_movement: float | None = None
    note: str


class ReplaySnapshot(StrictModel):
    symbol: str
    session_date: str
    index: int
    total_steps: int
    timestamp: datetime
    state: MarketBehavioralState
    historical_matches: list[dict[str, Any]]
    outcome_summary: dict[str, Any]
    evidence_package: dict[str, Any]
    replay_guardrail: str
