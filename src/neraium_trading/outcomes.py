from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pandas as pd

from neraium_intelligence import MemoryMatch

from .models import OutcomeWindow


class HistoricalOutcomeCalculator:
    """Describe what happened after completed historical matches.

    Outcomes are deliberately separate from similarity features so future bars
    cannot influence retrieval.
    """

    def __init__(self, features: pd.DataFrame, windows: Iterable[int] = (5, 15, 30, 60)) -> None:
        self.features = features.sort_values(["symbol", "timestamp"], kind="stable")
        self.windows = tuple(int(window) for window in windows)

    def for_match(self, match: MemoryMatch) -> dict[str, Any]:
        timestamp = pd.Timestamp(match.record.observed_at)
        symbol_frame = self.features[
            (self.features["symbol"] == match.record.subject)
            & (self.features["session_date"] == match.record.session_key)
        ].reset_index(drop=True)
        positions = symbol_frame.index[symbol_frame["timestamp"] == timestamp].tolist()
        if not positions:
            return {"status": "unavailable", "windows": {}, "reason": "Matched bar was not found."}
        position = positions[0]
        current = symbol_frame.iloc[position]
        windows: dict[str, dict[str, Any]] = {}
        for minutes in self.windows:
            window = self._fixed_window(symbol_frame, position, current, minutes)
            windows[f"{minutes}m"] = window.model_dump(mode="json")
        remainder = self._remainder(symbol_frame, position, current)
        windows["remainder_of_session"] = remainder.model_dump(mode="json")
        return {"status": "observed", "windows": windows}

    def _fixed_window(
        self,
        frame: pd.DataFrame,
        position: int,
        current: pd.Series,
        minutes: int,
    ) -> OutcomeWindow:
        target = pd.Timestamp(current["timestamp"]) + pd.Timedelta(minutes=minutes)
        future = frame.iloc[position + 1 :]
        through = future[future["timestamp"] <= target]
        at_or_after = future[future["timestamp"] >= target]
        if through.empty or at_or_after.empty:
            return OutcomeWindow(window=f"{minutes}m", available=False, note="The session ended before this window completed.")
        endpoint = at_or_after.iloc[0]
        if pd.Timestamp(endpoint["timestamp"]) > target + pd.Timedelta(minutes=1):
            return OutcomeWindow(window=f"{minutes}m", available=False, note="A data gap prevents a complete outcome window.")
        observed = future[future["timestamp"] <= endpoint["timestamp"]]
        return self._describe(f"{minutes}m", current, endpoint, observed)

    def _remainder(self, frame: pd.DataFrame, position: int, current: pd.Series) -> OutcomeWindow:
        future = frame.iloc[position + 1 :]
        if future.empty:
            return OutcomeWindow(window="remainder_of_session", available=False, note="No later session bars are available.")
        return self._describe("remainder_of_session", current, future.iloc[-1], future)

    @staticmethod
    def _describe(label: str, current: pd.Series, endpoint: pd.Series, future: pd.DataFrame) -> OutcomeWindow:
        close = float(current["close"])
        starting_above = float(current["close"]) >= float(current["vwap"])
        below_vwap = bool((future["close"] < future["vwap"]).any())
        above_vwap = bool((future["close"] >= future["vwap"]).any())
        opening_high = _number(current.get("opening_range_high"))
        opening_low = _number(current.get("opening_range_low"))
        session_high_move = float(future["high"].max()) / close - 1.0
        session_low_move = float(future["low"].min()) / close - 1.0
        return OutcomeWindow(
            window=label,
            available=True,
            forward_return=float(endpoint["close"]) / close - 1.0,
            maximum_favorable_movement=session_high_move,
            maximum_adverse_movement=session_low_move,
            vwap_lost=below_vwap if starting_above else False,
            vwap_reclaimed=above_vwap if not starting_above else False,
            opening_range_high_broken=(bool((future["high"] > opening_high).any()) if opening_high is not None else None),
            opening_range_low_broken=(bool((future["low"] < opening_low).any()) if opening_low is not None else None),
            session_high_movement=session_high_move,
            session_low_movement=session_low_move,
            note="Historical observation only; no recurrence or direction is implied.",
        )


def summarize_outcomes(outcomes: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    labels = sorted(
        {label for outcome in outcomes for label in outcome.get("windows", {})},
        key=lambda value: (value == "remainder_of_session", value),
    )
    for label in labels:
        windows = [
            outcome["windows"][label]
            for outcome in outcomes
            if label in outcome.get("windows", {}) and outcome["windows"][label].get("available")
        ]
        returns = [float(window["forward_return"]) for window in windows if window.get("forward_return") is not None]
        favorable = [float(window["maximum_favorable_movement"]) for window in windows if window.get("maximum_favorable_movement") is not None]
        adverse = [float(window["maximum_adverse_movement"]) for window in windows if window.get("maximum_adverse_movement") is not None]
        summary[label] = {
            "sample_count": len(returns),
            "forward_return_median": _median(returns),
            "forward_return_min": min(returns) if returns else None,
            "forward_return_max": max(returns) if returns else None,
            "maximum_favorable_median": _median(favorable),
            "maximum_adverse_median": _median(adverse),
            "positive_count": sum(value > 0 for value in returns),
            "negative_count": sum(value < 0 for value in returns),
            "interpretation": "Descriptive distribution across retrieved history; not a forecast.",
        }
    return summary


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _number(value: object) -> float | None:
    return None if value is None or pd.isna(value) else float(value)
