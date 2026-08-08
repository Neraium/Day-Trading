from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable, Protocol, Sequence

import numpy as np

from .data.calendar import USEquityCalendar
from .outcomes import OUTCOME_HORIZONS


class SessionEvaluator(Protocol):
    def evaluate(self, symbol: str, session_date: str, *, step: int = 15) -> dict[str, Any]: ...


ProgressCallback = Callable[[dict[str, object]], None]


@dataclass
class _HorizonAccumulator:
    session_forward_return_differences: list[float] = field(default_factory=list)
    retrieved_positive_return_frequencies: list[float] = field(default_factory=list)
    control_positive_return_frequencies: list[float] = field(default_factory=list)
    positive_return_frequency_differences: list[float] = field(default_factory=list)
    retrieved_mfe: list[float] = field(default_factory=list)
    control_mfe: list[float] = field(default_factory=list)
    mfe_differences: list[float] = field(default_factory=list)
    retrieved_mae: list[float] = field(default_factory=list)
    control_mae: list[float] = field(default_factory=list)
    mae_differences: list[float] = field(default_factory=list)
    total_paired_observations: int = 0


@dataclass
class _ConsensusAccumulator:
    timestamps_evaluated: int = 0
    points: list[tuple[float, float, float | None]] = field(default_factory=list)


@dataclass
class _ScopeAccumulator:
    sessions_attempted: int = 0
    sessions_completed: int = 0
    horizons: dict[str, _HorizonAccumulator] = field(
        default_factory=lambda: {horizon: _HorizonAccumulator() for horizon in OUTCOME_HORIZONS}
    )
    consensus: dict[str, _ConsensusAccumulator] = field(
        default_factory=lambda: {horizon: _ConsensusAccumulator() for horizon in OUTCOME_HORIZONS}
    )


class BatchRetrievalEvaluator:
    """Aggregate existing single-session diagnostics without changing their methodology."""

    def __init__(
        self,
        evaluator: SessionEvaluator,
        *,
        calendar: USEquityCalendar | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.calendar = calendar or USEquityCalendar()

    def evaluate(
        self,
        symbols: Sequence[str],
        start_date: str | date,
        end_date: str | date,
        *,
        step: int = 15,
        progress: ProgressCallback | None = None,
    ) -> dict[str, Any]:
        normalized_symbols = tuple(
            dict.fromkeys(symbol.strip().upper() for symbol in symbols if symbol.strip())
        )
        if not normalized_symbols:
            raise ValueError("at least one symbol is required")
        start = _date(start_date)
        end = _date(end_date)
        if start > end:
            raise ValueError("start date must be on or before end date")

        sessions = self.calendar.sessions(start, end)
        total_pairs = len(normalized_symbols) * len(sessions)
        if progress is not None:
            progress({"event": "start", "total": total_pairs})
        sampling_step = max(1, int(step))
        overall = _ScopeAccumulator()
        by_symbol = {symbol: _ScopeAccumulator() for symbol in normalized_symbols}
        errors: list[dict[str, str]] = []
        session_evaluate = getattr(
            self.evaluator,
            "evaluate_for_batch",
            self.evaluator.evaluate,
        )

        for symbol in normalized_symbols:
            symbol_scope = by_symbol[symbol]
            for session_date in sessions:
                overall.sessions_attempted += 1
                symbol_scope.sessions_attempted += 1
                try:
                    report = session_evaluate(symbol, session_date, step=sampling_step)
                except Exception as exc:  # A batch must preserve failures and continue other pairs.
                    errors.append(
                        {
                            "symbol": symbol,
                            "session_date": session_date,
                            "error_type": type(exc).__name__,
                            "message": str(exc),
                        }
                    )
                    if progress is not None:
                        progress(
                            {
                                "event": "pair",
                                "completed": overall.sessions_attempted,
                                "total": total_pairs,
                                "symbol": symbol,
                                "session_date": session_date,
                                "status": "failed",
                            }
                        )
                    continue

                overall.sessions_completed += 1
                symbol_scope.sessions_completed += 1
                _accumulate_report(overall, report)
                _accumulate_report(symbol_scope, report)
                if progress is not None:
                    progress(
                        {
                            "event": "pair",
                            "completed": overall.sessions_attempted,
                            "total": total_pairs,
                            "symbol": symbol,
                            "session_date": session_date,
                            "status": "completed",
                        }
                    )

        return {
            "evaluation_method": "batch-historical-outcome-discrimination-v1",
            "diagnostic_scope": "descriptive historical retrieval-outcome evaluation only",
            "symbols": list(normalized_symbols),
            "start_date": start.isoformat(),
            "end_date": end.isoformat(),
            "sample_step_minutes": sampling_step,
            "trading_session_count": len(sessions),
            "aggregation_method": (
                "Forward-return, positive-frequency, MFE, and MAE effects are unweighted means "
                "of comparable session-level summaries; paired observation counts are summed."
            ),
            "symbol_session_pairs_attempted": overall.sessions_attempted,
            "symbol_session_pairs_completed": overall.sessions_completed,
            "failed_session_count": len(errors),
            "errors": errors,
            "horizons": _summarize_horizons(overall),
            "directional_consensus": {
                "description": (
                    "Association across evaluated timestamps between the retrieved historical "
                    "positive-return fraction and observed historical neighborhood outcomes."
                ),
                "horizons": _summarize_consensus(overall),
                "non_predictive_note": (
                    "Directional consensus is descriptive, is not a forecast, and was not used "
                    "for retrieval, control matching, ranking, or tuning."
                ),
            },
            "per_symbol": {
                symbol: {
                    "sessions_attempted": scope.sessions_attempted,
                    "sessions_completed": scope.sessions_completed,
                    "failed_sessions": scope.sessions_attempted - scope.sessions_completed,
                    "horizons": _summarize_horizons(scope),
                    "directional_consensus": _summarize_consensus(scope),
                }
                for symbol, scope in by_symbol.items()
            },
            "safeguards": (
                "Each pair reuses the unchanged single-session evaluator. Outcomes remain "
                "post-retrieval diagnostics, matched controls remain metadata-only selections, "
                "and no result is used to tune retrieval or matching."
            ),
        }


def _accumulate_report(scope: _ScopeAccumulator, report: dict[str, Any]) -> None:
    session_horizons = report["session_summary"]["outcome_discrimination"]["horizons"]
    for horizon in OUTCOME_HORIZONS:
        comparison = session_horizons[horizon]
        accumulator = scope.horizons[horizon]
        paired_count = int(comparison.get("paired_comparable_count", 0))
        accumulator.total_paired_observations += paired_count
        if paired_count:
            _append_number(
                accumulator.session_forward_return_differences,
                comparison["differences"].get("mean_forward_return"),
            )
            _append_pair_and_difference(
                accumulator.retrieved_positive_return_frequencies,
                accumulator.control_positive_return_frequencies,
                accumulator.positive_return_frequency_differences,
                comparison["retrieved"].get("positive_return_frequency"),
                comparison["outcome_control"].get("positive_return_frequency"),
            )
        if int(comparison.get("paired_excursion_count", 0)):
            _append_pair_and_difference(
                accumulator.retrieved_mfe,
                accumulator.control_mfe,
                accumulator.mfe_differences,
                comparison["retrieved"].get("mean_maximum_favorable_excursion"),
                comparison["outcome_control"].get("mean_maximum_favorable_excursion"),
            )
            _append_pair_and_difference(
                accumulator.retrieved_mae,
                accumulator.control_mae,
                accumulator.mae_differences,
                comparison["retrieved"].get("mean_maximum_adverse_excursion"),
                comparison["outcome_control"].get("mean_maximum_adverse_excursion"),
            )

    for observation in report.get("observations", []):
        observation_horizons = observation.get("outcome_discrimination", {}).get("horizons", {})
        consensus_horizons = observation.get("directional_consensus", {})
        for horizon in OUTCOME_HORIZONS:
            consensus = scope.consensus[horizon]
            consensus.timestamps_evaluated += 1
            point = consensus_horizons.get(horizon, {})
            fraction = _number(point.get("positive_forward_return_fraction"))
            retrieved_mean = _number(point.get("mean_retrieved_forward_return"))
            if fraction is None or retrieved_mean is None:
                continue
            timestamp_difference = _number(
                observation_horizons.get(horizon, {})
                .get("differences", {})
                .get("mean_forward_return")
            )
            consensus.points.append((fraction, retrieved_mean, timestamp_difference))


def _summarize_horizons(scope: _ScopeAccumulator) -> dict[str, dict[str, Any]]:
    return {
        horizon: _summarize_horizon(
            accumulator,
            sessions_attempted=scope.sessions_attempted,
            sessions_completed=scope.sessions_completed,
        )
        for horizon, accumulator in scope.horizons.items()
    }


def _summarize_horizon(
    accumulator: _HorizonAccumulator,
    *,
    sessions_attempted: int,
    sessions_completed: int,
) -> dict[str, Any]:
    differences = accumulator.session_forward_return_differences
    return {
        "sessions_attempted": sessions_attempted,
        "sessions_completed": sessions_completed,
        "comparable_sessions": len(differences),
        "total_paired_observations": accumulator.total_paired_observations,
        "mean_retrieved_minus_control_forward_return": _mean(differences),
        "median_retrieved_minus_control_forward_return": _percentile(differences, 50),
        "session_level_difference_p25": _percentile(differences, 25),
        "session_level_difference_p75": _percentile(differences, 75),
        "sessions_retrieved_mean_return_beat_control_percentage": (
            100.0 * sum(value > 0 for value in differences) / len(differences)
            if differences
            else None
        ),
        "average_retrieved_positive_return_frequency": _mean(
            accumulator.retrieved_positive_return_frequencies
        ),
        "average_control_positive_return_frequency": _mean(
            accumulator.control_positive_return_frequencies
        ),
        "retrieved_minus_control_positive_return_frequency_difference": _mean(
            accumulator.positive_return_frequency_differences
        ),
        "average_retrieved_mfe": _mean(accumulator.retrieved_mfe),
        "average_control_mfe": _mean(accumulator.control_mfe),
        "retrieved_minus_control_mfe_difference": _mean(accumulator.mfe_differences),
        "average_retrieved_mae": _mean(accumulator.retrieved_mae),
        "average_control_mae": _mean(accumulator.control_mae),
        "retrieved_minus_control_mae_difference": _mean(accumulator.mae_differences),
    }


def _summarize_consensus(scope: _ScopeAccumulator) -> dict[str, dict[str, Any]]:
    return {
        horizon: _consensus_summary(accumulator)
        for horizon, accumulator in scope.consensus.items()
    }


def _consensus_summary(accumulator: _ConsensusAccumulator) -> dict[str, Any]:
    fractions = [point[0] for point in accumulator.points]
    retrieved_returns = [point[1] for point in accumulator.points]
    paired_points = [point for point in accumulator.points if point[2] is not None]
    low = [point for point in accumulator.points if point[0] < 0.5]
    high = [point for point in accumulator.points if point[0] >= 0.5]
    return {
        "timestamps_evaluated": accumulator.timestamps_evaluated,
        "timestamps_with_retrieved_outcomes": len(accumulator.points),
        "average_positive_consensus": _mean(fractions),
        "pearson_correlation_with_mean_retrieved_forward_return": _correlation(
            fractions,
            retrieved_returns,
        ),
        "pearson_correlation_with_retrieved_minus_control_mean_return": _correlation(
            [point[0] for point in paired_points],
            [float(point[2]) for point in paired_points],
        ),
        "below_50_percent_positive_consensus": _consensus_group(low),
        "at_least_50_percent_positive_consensus": _consensus_group(high),
    }


def _consensus_group(points: Sequence[tuple[float, float, float | None]]) -> dict[str, Any]:
    paired_differences = [float(point[2]) for point in points if point[2] is not None]
    return {
        "timestamp_count": len(points),
        "average_positive_consensus": _mean([point[0] for point in points]),
        "average_mean_retrieved_forward_return": _mean([point[1] for point in points]),
        "average_retrieved_minus_control_mean_return": _mean(paired_differences),
    }


def _append_pair_and_difference(
    left_values: list[float],
    right_values: list[float],
    differences: list[float],
    left: object,
    right: object,
) -> None:
    left_number = _number(left)
    right_number = _number(right)
    if left_number is None or right_number is None:
        return
    left_values.append(left_number)
    right_values.append(right_number)
    differences.append(left_number - right_number)


def _append_number(values: list[float], value: object) -> None:
    number = _number(value)
    if number is not None:
        values.append(number)


def _number(value: object) -> float | None:
    if value is None:
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _percentile(values: Sequence[float], percentile: int) -> float | None:
    return float(np.percentile(values, percentile)) if values else None


def _correlation(left: Sequence[float], right: Sequence[float]) -> float | None:
    if len(left) < 2 or len(left) != len(right):
        return None
    left_array = np.asarray(left, dtype=float)
    right_array = np.asarray(right, dtype=float)
    if np.ptp(left_array) == 0 or np.ptp(right_array) == 0:
        return None
    return float(np.corrcoef(left_array, right_array)[0, 1])


def _date(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)
