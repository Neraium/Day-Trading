from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from neraium_intelligence import MemoryMatch

from .data.calendar import USEquityCalendar
from .models import OutcomeWindow


OUTCOME_HORIZONS = ("5m", "15m", "30m", "60m", "remainder_of_session")
OUTCOME_COMPARISON_METRICS = (
    "observation_count",
    "median_forward_return",
    "mean_forward_return",
    "forward_return_p25",
    "forward_return_p75",
    "positive_return_frequency",
    "median_maximum_favorable_excursion",
    "mean_maximum_favorable_excursion",
    "median_maximum_adverse_excursion",
    "mean_maximum_adverse_excursion",
)


class HistoricalOutcomeCalculator:
    """Describe what happened after completed historical matches.

    Outcomes are deliberately separate from similarity features so future bars
    cannot influence retrieval.
    """

    def __init__(
        self,
        features: pd.DataFrame,
        windows: Iterable[int] = (5, 15, 30, 60),
        *,
        features_are_sorted: bool = False,
        session_bounds: dict[tuple[str, str], tuple[int, int]] | None = None,
    ) -> None:
        outcome_columns = [
            column
            for column in (
                "symbol",
                "session_date",
                "timestamp",
                "close",
                "high",
                "low",
                "vwap",
                "opening_range_high",
                "opening_range_low",
            )
            if column in features.columns
        ]
        outcome_features = features.loc[:, outcome_columns]
        self.features = (
            outcome_features.reset_index(drop=True)
            if features_are_sorted
            else outcome_features.sort_values(
                ["symbol", "timestamp"], kind="stable"
            ).reset_index(drop=True)
        )
        for column in (
            "close",
            "high",
            "low",
            "vwap",
            "opening_range_high",
            "opening_range_low",
        ):
            if column in self.features and not pd.api.types.is_numeric_dtype(
                self.features[column]
            ):
                self.features[column] = pd.to_numeric(
                    self.features[column], errors="coerce"
                )
        self.windows = tuple(int(window) for window in windows)
        self.calendar = USEquityCalendar()
        self._session_bounds = session_bounds or _session_bounds(self.features)
        self._session_position_cache: dict[tuple[str, str], dict[int, int]] = {}
        self._expected_minutes_cache: dict[str, pd.DatetimeIndex] = {}
        self._outcome_cache: dict[str, dict[str, Any]] = {}

    def for_match(self, match: MemoryMatch) -> dict[str, Any]:
        cached = self._outcome_cache.get(match.record.record_id)
        if cached is not None:
            return cached
        timestamp = pd.Timestamp(match.record.observed_at)
        symbol = match.record.subject
        session_key = str(match.record.session_key)
        symbol_frame = self._session(symbol, session_key)
        position = self._position(symbol, session_key, timestamp, symbol_frame)
        if position is None:
            result = {"status": "unavailable", "windows": {}, "reason": "Matched bar was not found."}
            self._outcome_cache[match.record.record_id] = result
            return result
        current = symbol_frame.iloc[position]
        windows: dict[str, dict[str, Any]] = {}
        for minutes in self.windows:
            window = self._fixed_window(symbol_frame, position, current, minutes)
            windows[f"{minutes}m"] = window.model_dump(mode="json")
        remainder = self._remainder(symbol_frame, position, current)
        windows["remainder_of_session"] = remainder.model_dump(mode="json")
        result = {"status": "observed", "windows": windows}
        self._outcome_cache[match.record.record_id] = result
        return result

    def _session(self, symbol: str, session_key: str | None) -> pd.DataFrame:
        bounds = self._session_bounds.get((symbol, str(session_key)))
        if bounds is None:
            return self.features.iloc[0:0]
        start, end = bounds
        return self.features.iloc[start:end]

    def _position(
        self,
        symbol: str,
        session_key: str,
        timestamp: pd.Timestamp,
        frame: pd.DataFrame,
    ) -> int | None:
        key = (symbol, session_key)
        positions = self._session_position_cache.get(key)
        if positions is None:
            positions = {
                pd.Timestamp(value).value: position
                for position, value in enumerate(frame["timestamp"])
            }
            self._session_position_cache[key] = positions
        return positions.get(timestamp.value)

    def _fixed_window(
        self,
        frame: pd.DataFrame,
        position: int,
        current: pd.Series,
        minutes: int,
    ) -> OutcomeWindow:
        target = pd.Timestamp(current["timestamp"]) + pd.Timedelta(minutes=minutes)
        future = frame.iloc[position + 1 :]
        if future.empty or pd.Timestamp(future.iloc[-1]["timestamp"]) < target:
            return OutcomeWindow(
                window=f"{minutes}m",
                available=False,
                note="The horizon endpoint observation is unavailable because the stored session ended first.",
            )
        observed = future[future["timestamp"] <= target]
        expected_timestamps = pd.date_range(
            start=pd.Timestamp(current["timestamp"]) + pd.Timedelta(minutes=1),
            end=target,
            freq="1min",
        )
        endpoints = observed[observed["timestamp"] == target]
        if endpoints.empty:
            return self._unavailable_endpoint(
                f"{minutes}m",
                current,
                observed,
                expected_timestamps,
                "The required horizon endpoint observation is missing.",
            )
        endpoint = endpoints.iloc[-1]
        return self._describe(
            f"{minutes}m",
            current,
            endpoint,
            observed,
            expected_timestamps,
        )

    def _remainder(self, frame: pd.DataFrame, position: int, current: pd.Series) -> OutcomeWindow:
        session_key = str(current["session_date"])
        expected_session = self._expected_minutes_cache.get(session_key)
        if expected_session is None:
            expected_session = self.calendar.expected_minutes(session_key)
            self._expected_minutes_cache[session_key] = expected_session
        expected_timestamps = expected_session[
            expected_session > pd.Timestamp(current["timestamp"])
        ]
        if expected_timestamps.empty:
            return OutcomeWindow(
                window="remainder_of_session",
                available=False,
                note="The matched state is already at the final official regular-session observation.",
            )
        final_timestamp = expected_timestamps[-1]
        future = frame.iloc[position + 1 :]
        observed = future[future["timestamp"] <= final_timestamp]
        endpoints = observed[observed["timestamp"] == final_timestamp]
        if endpoints.empty:
            return self._unavailable_endpoint(
                "remainder_of_session",
                current,
                observed,
                expected_timestamps,
                "The final official regular-session observation is missing.",
            )
        return self._describe(
            "remainder_of_session",
            current,
            endpoints.iloc[-1],
            observed,
            expected_timestamps,
        )

    @staticmethod
    def _unavailable_endpoint(
        label: str,
        current: pd.Series,
        observed: pd.DataFrame,
        expected_timestamps: pd.DatetimeIndex,
        note: str,
    ) -> OutcomeWindow:
        observed_count, expected_count, coverage, path_complete = _path_coverage(
            observed,
            expected_timestamps,
        )
        current_price = _valid_price(current.get("close"))
        if current_price is None:
            note = "The matched state does not have a valid current price."
        return OutcomeWindow(
            window=label,
            available=False,
            forward_return_complete=False,
            excursion_path_complete=path_complete,
            path_observation_count=observed_count,
            path_expected_observation_count=expected_count,
            path_coverage=coverage,
            note=note,
        )

    @staticmethod
    def _describe(
        label: str,
        current: pd.Series,
        endpoint: pd.Series,
        future: pd.DataFrame,
        expected_timestamps: pd.DatetimeIndex,
    ) -> OutcomeWindow:
        close = _valid_price(current.get("close"))
        endpoint_close = _valid_price(endpoint.get("close"))
        observed_count, expected_count, coverage, path_complete = _path_coverage(
            future,
            expected_timestamps,
        )
        if close is None:
            return OutcomeWindow(
                window=label,
                available=False,
                forward_return_complete=False,
                excursion_path_complete=path_complete,
                path_observation_count=observed_count,
                path_expected_observation_count=expected_count,
                path_coverage=coverage,
                note="The matched state does not have a valid current price.",
            )
        if endpoint_close is None:
            return OutcomeWindow(
                window=label,
                available=False,
                forward_return_complete=False,
                excursion_path_complete=path_complete,
                path_observation_count=observed_count,
                path_expected_observation_count=expected_count,
                path_coverage=coverage,
                note="The required endpoint observation does not have a valid price.",
            )

        high_path_complete = _complete_numeric_path(future, "high")
        low_path_complete = _complete_numeric_path(future, "low")
        excursion_path_complete = path_complete and high_path_complete and low_path_complete
        if not excursion_path_complete:
            gap_note = (
                "interior path gaps"
                if not path_complete
                else "missing or invalid high/low path data"
            )
            return OutcomeWindow(
                window=label,
                available=True,
                forward_return_complete=True,
                excursion_path_complete=False,
                path_observation_count=observed_count,
                path_expected_observation_count=expected_count,
                path_coverage=coverage,
                forward_return=endpoint_close / close - 1.0,
                note=(
                    f"The endpoint return is complete, but {gap_note} make MFE/MAE and other "
                    "path-dependent metrics unavailable."
                ),
            )

        current_vwap = _number(current.get("vwap"))
        vwap_path_complete = (
            current_vwap is not None
            and np.isfinite(current_vwap)
            and _complete_numeric_path(future, "close")
            and _complete_numeric_path(future, "vwap")
        )
        if vwap_path_complete:
            starting_above = close >= current_vwap
            below_vwap = bool((future["close"] < future["vwap"]).any())
            above_vwap = bool((future["close"] >= future["vwap"]).any())
            vwap_lost = below_vwap if starting_above else False
            vwap_reclaimed = above_vwap if not starting_above else False
        else:
            vwap_lost = None
            vwap_reclaimed = None
        opening_high = _number(current.get("opening_range_high"))
        opening_low = _number(current.get("opening_range_low"))
        session_high_move = float(future["high"].max()) / close - 1.0
        session_low_move = float(future["low"].min()) / close - 1.0
        return OutcomeWindow(
            window=label,
            available=True,
            forward_return_complete=True,
            excursion_path_complete=True,
            path_observation_count=observed_count,
            path_expected_observation_count=expected_count,
            path_coverage=coverage,
            forward_return=endpoint_close / close - 1.0,
            maximum_favorable_movement=session_high_move,
            maximum_adverse_movement=session_low_move,
            vwap_lost=vwap_lost,
            vwap_reclaimed=vwap_reclaimed,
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
            "forward_return_mean": float(np.mean(returns)) if returns else None,
            "forward_return_median": _median(returns),
            "forward_return_min": min(returns) if returns else None,
            "forward_return_max": max(returns) if returns else None,
            "maximum_favorable_median": _median(favorable),
            "maximum_adverse_median": _median(adverse),
            "positive_count": sum(value > 0 for value in returns),
            "negative_count": sum(value < 0 for value in returns),
            "positive_return_frequency": (
                sum(value > 0 for value in returns) / len(returns) if returns else None
            ),
            "interpretation": "Descriptive distribution across retrieved history; not a forecast.",
        }
    return summary


def compare_outcome_groups(
    retrieved_outcomes: Sequence[dict[str, Any]],
    control_outcomes: Sequence[dict[str, Any] | None],
    *,
    horizons: Sequence[str] = OUTCOME_HORIZONS,
) -> dict[str, dict[str, Any]]:
    """Compare paired descriptive outcomes after retrieval and control selection."""

    comparisons: dict[str, dict[str, Any]] = {}
    for horizon in horizons:
        paired = _paired_horizon(retrieved_outcomes, control_outcomes, horizon)
        retrieved = paired["retrieved"]
        outcome_control = paired["outcome_control"]
        comparisons[horizon] = {
            "statistics_scope": (
                "Forward-return statistics use only retrieved/control pairs with both endpoints; "
                "MFE/MAE use only those pairs with complete paths on both sides."
            ),
            "retrieved_available_count": paired["retrieved_available_count"],
            "control_available_count": paired["control_available_count"],
            "paired_comparable_count": paired["paired_comparable_count"],
            "excluded_count": paired["excluded_count"],
            "excluded_reasons": paired["excluded_reasons"],
            "paired_excursion_count": paired["paired_excursion_count"],
            "excursion_excluded_count": paired["excursion_excluded_count"],
            "excursion_excluded_reasons": paired["excursion_excluded_reasons"],
            "retrieved": retrieved,
            "outcome_control": outcome_control,
            "differences": {
                "direction": "retrieved_minus_outcome_control",
                **{
                    metric: (
                        paired["paired_comparable_count"]
                        if metric == "observation_count"
                        else _metric_difference(retrieved[metric], outcome_control[metric])
                    )
                    for metric in OUTCOME_COMPARISON_METRICS
                },
                "paired_forward_return_distribution": _paired_difference_distribution(
                    paired["return_pairs"],
                    "forward_return",
                ),
            },
        }
    return comparisons


def _paired_horizon(
    retrieved_outcomes: Sequence[dict[str, Any]],
    control_outcomes: Sequence[dict[str, Any] | None],
    horizon: str,
) -> dict[str, Any]:
    requested_count = len(retrieved_outcomes)
    controls = list(control_outcomes[:requested_count])
    controls.extend([None] * (requested_count - len(controls)))
    retrieved_windows: list[dict[str, Any] | None] = []
    control_windows: list[dict[str, Any] | None] = []
    retrieved_reasons: Counter[str] = Counter()
    control_reasons: Counter[str] = Counter()
    excluded_reasons: Counter[str] = Counter()

    for retrieved_outcome, control_outcome in zip(retrieved_outcomes, controls, strict=True):
        retrieved_window, retrieved_reason = _available_window(retrieved_outcome, horizon)
        control_window, control_reason = _available_window(control_outcome, horizon)
        retrieved_windows.append(retrieved_window)
        control_windows.append(control_window)
        if retrieved_reason:
            retrieved_reasons[retrieved_reason] += 1
        if control_reason:
            control_reasons[control_reason] += 1
        if retrieved_window is not None and control_window is not None:
            continue
        if control_outcome is None:
            excluded_reasons["outcome_control_unmatched"] += 1
        elif retrieved_window is None and control_window is None:
            excluded_reasons["both_forward_returns_unavailable"] += 1
        elif retrieved_window is None:
            excluded_reasons["retrieved_forward_return_unavailable"] += 1
        else:
            excluded_reasons["outcome_control_forward_return_unavailable"] += 1

    return_pairs = [
        (retrieved, control)
        for retrieved, control in zip(retrieved_windows, control_windows, strict=True)
        if retrieved is not None and control is not None
    ]
    excursion_pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    excursion_excluded_reasons: Counter[str] = Counter()
    for retrieved, control in return_pairs:
        retrieved_complete = _excursion_complete(retrieved)
        control_complete = _excursion_complete(control)
        if retrieved_complete and control_complete:
            excursion_pairs.append((retrieved, control))
        elif not retrieved_complete and not control_complete:
            excursion_excluded_reasons["both_excursion_paths_incomplete"] += 1
        elif not retrieved_complete:
            excursion_excluded_reasons["retrieved_excursion_path_incomplete"] += 1
        else:
            excursion_excluded_reasons["outcome_control_excursion_path_incomplete"] += 1

    retrieved_available_count = sum(window is not None for window in retrieved_windows)
    control_available_count = sum(window is not None for window in control_windows)
    paired_count = len(return_pairs)
    return {
        "retrieved": _summarize_paired_side(
            [pair[0] for pair in return_pairs],
            [pair[0] for pair in excursion_pairs],
            requested_count=requested_count,
            available_count=retrieved_available_count,
            unavailable_reasons=retrieved_reasons,
        ),
        "outcome_control": _summarize_paired_side(
            [pair[1] for pair in return_pairs],
            [pair[1] for pair in excursion_pairs],
            requested_count=requested_count,
            available_count=control_available_count,
            unavailable_reasons=control_reasons,
        ),
        "retrieved_available_count": retrieved_available_count,
        "control_available_count": control_available_count,
        "paired_comparable_count": paired_count,
        "excluded_count": requested_count - paired_count,
        "excluded_reasons": dict(sorted(excluded_reasons.items())),
        "paired_excursion_count": len(excursion_pairs),
        "excursion_excluded_count": paired_count - len(excursion_pairs),
        "excursion_excluded_reasons": dict(sorted(excursion_excluded_reasons.items())),
        "return_pairs": return_pairs,
    }


def _available_window(
    outcome: dict[str, Any] | None,
    horizon: str,
) -> tuple[dict[str, Any] | None, str | None]:
    if outcome is None:
        return None, "No matched outcome-control state was available."
    if outcome.get("status") != "observed":
        return None, str(outcome.get("reason") or "Historical outcome was unavailable.")
    window = outcome.get("windows", {}).get(horizon)
    if not window:
        return None, "The requested outcome horizon was not calculated."
    if (
        not window.get("available")
        or window.get("forward_return") is None
        or window.get("forward_return_complete") is False
    ):
        return None, str(window.get("note") or "The forward-return endpoint was unavailable.")
    return window, None


def _summarize_paired_side(
    return_windows: Sequence[dict[str, Any]],
    excursion_windows: Sequence[dict[str, Any]],
    *,
    requested_count: int,
    available_count: int,
    unavailable_reasons: Counter[str],
) -> dict[str, Any]:
    returns = _window_values(return_windows, "forward_return")
    favorable = _window_values(excursion_windows, "maximum_favorable_movement")
    adverse = _window_values(excursion_windows, "maximum_adverse_movement")
    coverages = _window_values(return_windows, "path_coverage")
    path_complete_count = sum(_excursion_complete(window) for window in return_windows)
    return {
        "status": "observed" if returns else "insufficient_observations",
        "requested_count": requested_count,
        "available_count": available_count,
        "unavailable_count": requested_count - available_count,
        "unavailable_reasons": dict(sorted(unavailable_reasons.items())),
        "observation_count": len(returns),
        "unpaired_available_count": available_count - len(returns),
        "missing_forward_return_count": 0,
        "excursion_path_complete_count": path_complete_count,
        "excursion_path_incomplete_count": len(return_windows) - path_complete_count,
        "mean_excursion_path_coverage": float(np.mean(coverages)) if coverages else None,
        "favorable_excursion_observation_count": len(favorable),
        "adverse_excursion_observation_count": len(adverse),
        "median_forward_return": _percentile(returns, 50),
        "mean_forward_return": float(np.mean(returns)) if returns else None,
        "forward_return_p25": _percentile(returns, 25),
        "forward_return_p75": _percentile(returns, 75),
        "positive_return_frequency": (
            sum(value > 0 for value in returns) / len(returns) if returns else None
        ),
        "median_maximum_favorable_excursion": _percentile(favorable, 50),
        "mean_maximum_favorable_excursion": float(np.mean(favorable)) if favorable else None,
        "median_maximum_adverse_excursion": _percentile(adverse, 50),
        "mean_maximum_adverse_excursion": float(np.mean(adverse)) if adverse else None,
    }


def _excursion_complete(window: dict[str, Any]) -> bool:
    explicit = window.get("excursion_path_complete")
    if explicit is not None:
        return bool(explicit)
    return (
        window.get("maximum_favorable_movement") is not None
        and window.get("maximum_adverse_movement") is not None
    )


def _paired_difference_distribution(
    pairs: Sequence[tuple[dict[str, Any], dict[str, Any]]],
    field: str,
) -> dict[str, float | int | None]:
    values = [float(retrieved[field]) - float(control[field]) for retrieved, control in pairs]
    return {
        "count": len(values),
        "mean": float(np.mean(values)) if values else None,
        "p25": _percentile(values, 25),
        "median": _percentile(values, 50),
        "p75": _percentile(values, 75),
    }


def _summarize_horizon(outcomes: Sequence[dict[str, Any]], horizon: str) -> dict[str, Any]:
    """Retained for callers that need an unpaired, single-group summary."""

    windows: list[dict[str, Any]] = []
    unavailable_reasons: Counter[str] = Counter()
    for outcome in outcomes:
        window, reason = _available_window(outcome, horizon)
        if window is not None:
            windows.append(window)
        elif reason:
            unavailable_reasons[reason] += 1

    returns = _window_values(windows, "forward_return")
    excursion_windows = [window for window in windows if _excursion_complete(window)]
    favorable = _window_values(excursion_windows, "maximum_favorable_movement")
    adverse = _window_values(excursion_windows, "maximum_adverse_movement")
    requested_count = len(outcomes)
    available_count = len(windows)
    return {
        "status": "observed" if returns else "insufficient_observations",
        "requested_count": requested_count,
        "available_count": available_count,
        "unavailable_count": requested_count - available_count,
        "unavailable_reasons": dict(sorted(unavailable_reasons.items())),
        "observation_count": len(returns),
        "missing_forward_return_count": available_count - len(returns),
        "favorable_excursion_observation_count": len(favorable),
        "adverse_excursion_observation_count": len(adverse),
        "median_forward_return": _percentile(returns, 50),
        "mean_forward_return": float(np.mean(returns)) if returns else None,
        "forward_return_p25": _percentile(returns, 25),
        "forward_return_p75": _percentile(returns, 75),
        "positive_return_frequency": (
            sum(value > 0 for value in returns) / len(returns) if returns else None
        ),
        "median_maximum_favorable_excursion": _percentile(favorable, 50),
        "mean_maximum_favorable_excursion": float(np.mean(favorable)) if favorable else None,
        "median_maximum_adverse_excursion": _percentile(adverse, 50),
        "mean_maximum_adverse_excursion": float(np.mean(adverse)) if adverse else None,
    }


def _median(values: list[float]) -> float | None:
    return float(np.median(values)) if values else None


def _window_values(windows: Sequence[dict[str, Any]], field: str) -> list[float]:
    return [float(window[field]) for window in windows if window.get(field) is not None]


def _percentile(values: Sequence[float], percentile: int) -> float | None:
    return float(np.percentile(values, percentile)) if values else None


def _metric_difference(retrieved: object, outcome_control: object) -> float | int | None:
    if retrieved is None or outcome_control is None:
        return None
    difference = float(retrieved) - float(outcome_control)
    return int(difference) if isinstance(retrieved, int) and isinstance(outcome_control, int) else difference


def _path_coverage(
    observed: pd.DataFrame,
    expected_timestamps: pd.DatetimeIndex,
) -> tuple[int, int, float | None, bool]:
    expected_count = len(expected_timestamps)
    observed_timestamps = pd.DatetimeIndex(observed["timestamp"]).unique().sort_values()
    observed_count = int(observed_timestamps.isin(expected_timestamps).sum())
    coverage = observed_count / expected_count if expected_count else None
    path_complete = bool(observed_timestamps.equals(expected_timestamps))
    return observed_count, expected_count, coverage, path_complete


def _complete_numeric_path(frame: pd.DataFrame, column: str) -> bool:
    if column not in frame.columns or frame.empty:
        return False
    series = frame[column]
    values = (
        series.to_numpy(dtype=float, copy=False)
        if pd.api.types.is_numeric_dtype(series)
        else pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    )
    return bool(np.isfinite(values).all())


def _session_bounds(frame: pd.DataFrame) -> dict[tuple[str, str], tuple[int, int]]:
    if frame.empty:
        return {}
    keys = frame[["symbol", "session_date"]].astype(str)
    starts = np.flatnonzero(keys.ne(keys.shift()).any(axis=1).to_numpy())
    ends = np.append(starts[1:], len(frame))
    return {
        (str(frame.iloc[start]["symbol"]), str(frame.iloc[start]["session_date"])): (
            int(start),
            int(end),
        )
        for start, end in zip(starts, ends, strict=True)
    }


def _number(value: object) -> float | None:
    return None if value is None or pd.isna(value) else float(value)


def _valid_price(value: object) -> float | None:
    number = _number(value)
    return number if number is not None and np.isfinite(number) and number > 0 else None
