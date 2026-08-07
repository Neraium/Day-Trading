from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .features import finite_feature_values
from .models import (
    GapContext,
    MarketBehavioralState,
    PersistenceBehavior,
    PriceBehavior,
    RelativeStrengthContext,
    VolatilityBehavior,
    VolumeBehavior,
)


MEMORY_FEATURE_COLUMNS = [
    "minute_of_session",
    "return_5m",
    "return_15m",
    "cumulative_session_return",
    "distance_from_vwap",
    "relative_volume",
    "rolling_volume_ratio",
    "realized_volatility_15m",
    "distance_from_opening_range_high",
    "distance_from_opening_range_low",
    "gap_from_previous_close",
    "distance_from_previous_day_close",
    "spy_relative_performance",
    "qqq_relative_performance",
    "sector_relative_performance",
    "spy_return_5m",
    "qqq_return_5m",
    "sector_return_5m",
    "directional_persistence_5m",
    "above_vwap_ratio_5m",
]


class MarketStateBuilder:
    def build(
        self,
        row: pd.Series | dict[str, Any],
        *,
        previous: pd.Series | dict[str, Any] | None = None,
        source_is_synthetic: bool = False,
    ) -> MarketBehavioralState:
        current = row.to_dict() if isinstance(row, pd.Series) else dict(row)
        prior = previous.to_dict() if isinstance(previous, pd.Series) else (dict(previous) if previous else {})
        minute = int(current["minute_of_session"])
        distance_vwap = _number(current.get("distance_from_vwap"))
        distance_high = _number(current.get("distance_from_opening_range_high"))
        distance_low = _number(current.get("distance_from_opening_range_low"))
        relative_volume = _number(current.get("relative_volume"))
        realized_vol = _number(current.get("realized_volatility_15m"))
        vwap_relationship = "unknown" if distance_vwap is None else "above" if distance_vwap >= 0 else "below"
        opening_position = _opening_position(distance_high, distance_low, minute)
        observed = _observed_behavior(current, vwap_relationship, opening_position)
        changes = _relationship_changes(current, prior)
        issues = [
            f"{label} unavailable"
            for key, label in (
                ("relative_volume", "relative volume history"),
                ("previous_day_close", "previous-day context"),
                ("spy_relative_performance", "SPY context"),
                ("qqq_relative_performance", "QQQ context"),
            )
            if _number(current.get(key)) is None
        ]
        persistence = _number(current.get("directional_persistence_5m"))
        above_ratio = _number(current.get("above_vwap_ratio_5m"))
        return MarketBehavioralState(
            symbol=str(current["symbol"]),
            timestamp=pd.Timestamp(current["timestamp"]).to_pydatetime(),
            session_date=str(current["session_date"]),
            minutes_since_open=minute,
            time_of_day=_time_band(minute),
            price=PriceBehavior(
                close=float(current["close"]),
                return_1m=_number(current.get("return_1m")),
                return_5m=_number(current.get("return_5m")),
                return_15m=_number(current.get("return_15m")),
                cumulative_session_return=_number(current.get("cumulative_session_return")),
                vwap=_number(current.get("vwap")),
                distance_from_vwap=distance_vwap,
                vwap_relationship=vwap_relationship,
                opening_range_position=opening_position,
                distance_from_opening_range_high=distance_high,
                distance_from_opening_range_low=distance_low,
            ),
            volume=VolumeBehavior(
                volume=float(current["volume"]),
                relative_volume=relative_volume,
                rolling_volume_ratio=_number(current.get("rolling_volume_ratio")),
                condition=_volume_condition(relative_volume),
            ),
            volatility=VolatilityBehavior(
                realized_volatility=realized_vol,
                condition=_volatility_condition(realized_vol),
            ),
            relative_strength=RelativeStrengthContext(
                spy_relative_performance=_number(current.get("spy_relative_performance")),
                qqq_relative_performance=_number(current.get("qqq_relative_performance")),
                sector_symbol=_string_or_none(current.get("sector_symbol")),
                sector_relative_performance=_number(current.get("sector_relative_performance")),
                spy_return_5m=_number(current.get("spy_return_5m")),
                qqq_return_5m=_number(current.get("qqq_return_5m")),
                sector_return_5m=_number(current.get("sector_return_5m")),
            ),
            gap_context=GapContext(
                gap_from_previous_close=_number(current.get("gap_from_previous_close")),
                distance_from_previous_day_high=_number(current.get("distance_from_previous_day_high")),
                distance_from_previous_day_low=_number(current.get("distance_from_previous_day_low")),
                distance_from_previous_day_close=_number(current.get("distance_from_previous_day_close")),
            ),
            persistence=PersistenceBehavior(
                directional_persistence_5m=persistence,
                above_vwap_ratio_5m=above_ratio,
                description=_persistence_description(persistence, above_ratio, vwap_relationship),
            ),
            observed_behavior=observed,
            relationship_changes=changes,
            memory_features=finite_feature_values(current, MEMORY_FEATURE_COLUMNS),
            data_quality_issues=issues,
            source_is_synthetic=source_is_synthetic,
        )


def _observed_behavior(current: dict[str, Any], vwap: str, opening: str) -> list[str]:
    descriptions: list[str] = []
    cumulative = _number(current.get("cumulative_session_return"))
    return_5m = _number(current.get("return_5m"))
    if cumulative is not None:
        direction = "higher" if cumulative > 0.001 else "lower" if cumulative < -0.001 else "near its open"
        descriptions.append(f"Price is {direction} for the session ({cumulative:+.2%}).")
    if return_5m is not None and abs(return_5m) >= 0.002:
        descriptions.append(f"The latest five-minute move is {'positive' if return_5m > 0 else 'negative'} ({return_5m:+.2%}).")
    descriptions.append(f"Price is {vwap} VWAP and {opening.replace('_', ' ')} the opening range.")
    rvol = _number(current.get("relative_volume"))
    if rvol is not None:
        descriptions.append(f"Cumulative volume is running at {rvol:.2f}x its prior same-time average.")
    qqq_relative = _number(current.get("qqq_relative_performance"))
    if qqq_relative is not None and abs(qqq_relative) >= 0.002:
        descriptions.append(f"Performance versus QQQ is {qqq_relative:+.2%} this session.")
    return descriptions


def _relationship_changes(current: dict[str, Any], prior: dict[str, Any]) -> list[str]:
    if not prior:
        return []
    changes: list[str] = []
    current_distance = _number(current.get("distance_from_vwap"))
    prior_distance = _number(prior.get("distance_from_vwap"))
    if current_distance is not None and prior_distance is not None:
        if current_distance >= 0 > prior_distance:
            changes.append("Price reclaimed VWAP on this minute.")
        elif current_distance < 0 <= prior_distance:
            changes.append("Price lost VWAP on this minute.")
    current_high = _number(current.get("distance_from_opening_range_high"))
    prior_high = _number(prior.get("distance_from_opening_range_high"))
    if current_high is not None and prior_high is not None and current_high >= 0 > prior_high:
        changes.append("Price moved above the opening-range high.")
    current_low = _number(current.get("distance_from_opening_range_low"))
    prior_low = _number(prior.get("distance_from_opening_range_low"))
    if current_low is not None and prior_low is not None and current_low <= 0 < prior_low:
        changes.append("Price moved below the opening-range low.")
    current_relative = _number(current.get("sector_relative_performance"))
    prior_relative = _number(prior.get("sector_relative_performance"))
    if current_relative is not None and prior_relative is not None:
        delta = current_relative - prior_relative
        if abs(delta) >= 0.0015:
            changes.append(
                f"Sector-relative strength {'improved' if delta > 0 else 'weakened'} by {abs(delta):.2%} since the prior minute."
            )
    return changes


def _opening_position(distance_high: float | None, distance_low: float | None, minute: int) -> str:
    if distance_high is None or distance_low is None:
        return "forming" if minute < 15 else "unknown"
    if distance_high > 0:
        return "above"
    if distance_low < 0:
        return "below"
    return "inside"


def _volume_condition(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value >= 1.5:
        return "elevated"
    if value <= 0.7:
        return "light"
    return "typical"


def _volatility_condition(value: float | None) -> str:
    if value is None:
        return "unknown"
    if value >= 0.35:
        return "elevated"
    if value <= 0.12:
        return "subdued"
    return "moderate"


def _time_band(minute: int) -> str:
    if minute < 30:
        return "opening"
    if minute < 120:
        return "morning"
    if minute < 300:
        return "midday"
    return "closing"


def _persistence_description(persistence: float | None, ratio: float | None, relationship: str) -> str:
    if persistence is None:
        return "Persistence is not yet measurable."
    strength = "persistent" if persistence >= 0.6 else "mixed"
    if ratio is None:
        return f"Recent directional movement is {strength}; VWAP persistence is unknown."
    return f"Recent directional movement is {strength}; {ratio:.0%} of the last five observations were above VWAP (currently {relationship})."


def _number(value: object) -> float | None:
    if value is None or pd.isna(value):
        return None
    numeric = float(value)
    return numeric if np.isfinite(numeric) else None


def _string_or_none(value: object) -> str | None:
    return None if value is None or pd.isna(value) else str(value)
