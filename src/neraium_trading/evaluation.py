from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Sequence

import numpy as np
import pandas as pd
from neraium_intelligence import MemoryMatch, MemoryRecord

from .data.calendar import USEquityCalendar
from .models import MarketBehavioralState
from .outcomes import (
    OUTCOME_COMPARISON_METRICS,
    OUTCOME_HORIZONS,
    compare_outcome_groups,
    summarize_outcomes,
)
from .replay import HistoricalReplayEngine


RETRIEVED_NEIGHBORHOOD_SIZE = 18
RANDOM_BASELINE_SEED = 734_921
OUTCOME_CONTROL_TOLERANCES = (0, 5, 10, 15)

SUMMARY_METRICS = (
    "retrieved_mean_similarity",
    "retrieved_strongest_similarity",
    "random_baseline_mean_similarity",
    "random_baseline_strongest_similarity",
    "retrieved_mean_absolute_lift",
    "retrieved_mean_relative_lift",
    "retrieved_mean_similarity_percentile_rank",
    "strongest_retrieved_similarity_percentile_rank",
    "candidate_pool_size",
    "match_set_jaccard_stability",
)


class RetrievalEvaluator:
    """Evaluate retrieval and historical outcomes without prediction or optimization."""

    def __init__(
        self,
        replay: HistoricalReplayEngine,
        *,
        random_seed: int = RANDOM_BASELINE_SEED,
    ) -> None:
        self.replay = replay
        self.random_seed = int(random_seed)
        self._calendar = USEquityCalendar()
        self._outcome_opportunity_cache: dict[str, frozenset[str]] = {}
        self._official_minutes_cache: dict[str, pd.DatetimeIndex] = {}

    def evaluate(self, symbol: str, session_date: str, *, step: int = 15) -> dict[str, Any]:
        """Return the unchanged, detailed single-session diagnostic."""

        return self._evaluate(symbol, session_date, step=step, compact=False)

    def evaluate_for_batch(
        self,
        symbol: str,
        session_date: str,
        *,
        step: int = 15,
    ) -> dict[str, Any]:
        """Return only fields consumed by batch aggregation."""

        return self._evaluate(symbol, session_date, step=step, compact=True)

    def _evaluate(
        self,
        symbol: str,
        session_date: str,
        *,
        step: int,
        compact: bool,
    ) -> dict[str, Any]:
        symbol = symbol.upper()
        session = self.replay._session(symbol, session_date)
        if session.empty:
            raise ValueError(f"no replay data for {symbol} on {session_date}")
        session_start = _as_utc_timestamp(session.iloc[0]["timestamp"])
        sampling_step = max(1, int(step))
        observations: list[dict[str, Any]] = []
        previous_ids: set[str] | None = None
        session_retrieved_outcomes: list[dict[str, Any]] = []
        session_control_outcomes: list[dict[str, Any] | None] = []
        session_control_selections: list[OutcomeControlSelection] = []

        for index in range(0, len(session), sampling_step):
            _, state = self.replay._state_from_session(session, index)
            if compact:
                retrieval = self.replay.memory.retrieve(
                    state,
                    limit=RETRIEVED_NEIGHBORHOOD_SIZE,
                )
                candidates = self.replay.memory.repository.candidates_for(state)
                diagnostic = None
            else:
                diagnostic = self.replay.memory.diagnostic_retrieval(
                    state,
                    limit=RETRIEVED_NEIGHBORHOOD_SIZE,
                )
                retrieval = diagnostic.retrieval
                candidates = diagnostic.candidates
            _assert_causal_candidate_universe(
                candidates,
                state=state,
                session_start=session_start,
            )
            if retrieval.eligible_count != len(candidates):
                raise ValueError(
                    "production candidate repository returned records outside the similarity engine's "
                    "eligible universe"
                )

            retrieved = retrieval.matches
            if not compact:
                assert diagnostic is not None
                retrieved_ids = {match.record.record_id for match in retrieved}
                retrieved_similarities = _similarities(retrieved)
                all_candidate_similarities = _similarities(diagnostic.comparable_matches)

                random_records = _deterministic_random_baseline(
                    diagnostic.candidates,
                    size=RETRIEVED_NEIGHBORHOOD_SIZE,
                    seed=self.random_seed,
                    state=state,
                )
                comparable_by_id = {
                    match.record.record_id: match for match in diagnostic.comparable_matches
                }
                random_matches = [
                    comparable_by_id.get(record.record_id)
                    or self.replay.memory.similarity.compare(diagnostic.query, record)
                    for record in random_records
                ]
                random_similarities = _similarities(random_matches)

            outcome_control_selections = _deterministic_outcome_controls(
                retrieved,
                candidates,
                seed=self.random_seed,
                state=state,
                session_start=session_start,
                calendar=self._calendar,
                opportunity_cache=self._outcome_opportunity_cache,
                official_minutes_cache=self._official_minutes_cache,
            )

            # Outcomes are read only after production retrieval and the metadata-only
            # outcome control are finalized. Detailed reports also finalize their
            # unchanged random similarity baseline before this point.
            # They never participate in production eligibility, scoring, or ranking.
            retrieved_outcomes = [
                self.replay.outcomes.for_match(match) for match in retrieved
            ]
            control_outcomes = [
                (
                    self.replay.outcomes.for_match(
                        _OutcomeRecordReference(selection.control_record)
                    )
                    if selection.control_record is not None
                    else None
                )
                for selection in outcome_control_selections
            ]
            outcome_discrimination = compare_outcome_groups(
                retrieved_outcomes,
                control_outcomes,
            )
            retrieved_outcome_summary = summarize_outcomes(retrieved_outcomes)
            session_retrieved_outcomes.extend(retrieved_outcomes)
            session_control_outcomes.extend(control_outcomes)
            if compact:
                observations.append(
                    {
                        "outcome_discrimination": {"horizons": outcome_discrimination},
                        "directional_consensus": {
                            horizon: _directional_consensus(
                                retrieved_outcome_summary.get(horizon, {}),
                                retrieved_match_count=len(retrieved),
                            )
                            for horizon in OUTCOME_HORIZONS
                        },
                    }
                )
                continue

            session_control_selections.extend(outcome_control_selections)

            retrieved_mean = _mean(retrieved_similarities)
            retrieved_strongest = _maximum(retrieved_similarities)
            random_mean = _mean(random_similarities)
            random_strongest = _maximum(random_similarities)
            absolute_lift = _difference(retrieved_mean, random_mean)
            relative_lift = _relative_lift(retrieved_mean, random_mean)
            stability = _jaccard(retrieved_ids, previous_ids)

            observations.append(
                {
                    "timestamp": state.timestamp.isoformat(),
                    "sample_index": index,
                    "match_count": len(retrieved),
                    "retrieved_neighborhood": [
                        _serialize_match(match, position=position)
                        for position, match in enumerate(retrieved, start=1)
                    ],
                    "random_baseline": [
                        _serialize_match(match, position=position)
                        for position, match in enumerate(random_matches, start=1)
                    ],
                    "retrieved_mean_similarity": retrieved_mean,
                    "retrieved_strongest_similarity": retrieved_strongest,
                    "random_baseline_mean_similarity": random_mean,
                    "random_baseline_strongest_similarity": random_strongest,
                    "retrieved_mean_absolute_lift": absolute_lift,
                    "retrieved_mean_relative_lift": relative_lift,
                    "retrieved_mean_similarity_percentile_rank": _percentile_rank(
                        retrieved_mean,
                        all_candidate_similarities,
                    ),
                    "strongest_retrieved_similarity_percentile_rank": _percentile_rank(
                        retrieved_strongest,
                        all_candidate_similarities,
                    ),
                    "candidate_pool_size": diagnostic.retrieval.eligible_count,
                    "comparable_candidate_count": len(all_candidate_similarities),
                    "candidate_similarity_distribution": {
                        "scope": "full_eligible_candidate_pool",
                        "eligible_count": diagnostic.retrieval.eligible_count,
                        "comparable_count": len(all_candidate_similarities),
                        "insufficient_evidence_count": (
                            diagnostic.retrieval.eligible_count - len(all_candidate_similarities)
                        ),
                        **_distribution(all_candidate_similarities),
                    },
                    "match_set_jaccard_stability": stability,
                    "random_baseline_requested_size": RETRIEVED_NEIGHBORHOOD_SIZE,
                    "random_baseline_actual_size": len(random_records),
                    "random_baseline_comparable_count": len(random_similarities),
                    "outcome_control": [
                        _serialize_outcome_control(selection)
                        for selection in outcome_control_selections
                    ],
                    "outcome_control_matching": _control_matching_summary(
                        outcome_control_selections
                    ),
                    "outcome_discrimination": {
                        "comparison_direction": "retrieved_minus_outcome_control",
                        "horizons": outcome_discrimination,
                        "non_predictive_note": (
                            "Historical outcomes are descriptive diagnostics calculated only after "
                            "retrieval and pairwise session-time control matching; they are not "
                            "similarity inputs, forecasts, or tuning objectives."
                        ),
                    },
                    "directional_consensus": {
                        horizon: _directional_consensus(
                            retrieved_outcome_summary.get(horizon, {}),
                            retrieved_match_count=len(retrieved),
                        )
                        for horizon in OUTCOME_HORIZONS
                    },
                    "weak_match_count": sum(value < 0.45 for value in retrieved_similarities),
                    "insufficient_evidence": not retrieved,
                    # Backward-compatible names from retrieval-diagnostics-v1.
                    "mean_similarity": retrieved_mean,
                    "strongest_similarity": retrieved_strongest,
                    "match_stability": stability,
                }
            )
            previous_ids = retrieved_ids

        session_outcome_horizons = compare_outcome_groups(
            session_retrieved_outcomes,
            session_control_outcomes,
        )
        if compact:
            return {
                "session_summary": {
                    "outcome_discrimination": {"horizons": session_outcome_horizons}
                },
                "observations": observations,
            }
        distributions = {
            metric: _distribution(
                [observation[metric] for observation in observations]
            )
            for metric in SUMMARY_METRICS
        }
        averages = {
            metric: distribution["mean"]
            for metric, distribution in distributions.items()
        }
        timestamp_outcome_differences = {
            horizon: {
                metric: _distribution(
                    [
                        observation["outcome_discrimination"]["horizons"][horizon][
                            "differences"
                        ][metric]
                        for observation in observations
                    ]
                )
                for metric in OUTCOME_COMPARISON_METRICS
            }
            for horizon in OUTCOME_HORIZONS
        }
        match_counts = [int(item["match_count"]) for item in observations]
        return {
            "symbol": symbol,
            "session_date": session_date,
            "evaluation_method": "chronological-retrieval-and-matched-outcome-discrimination-v4",
            "diagnostic_scope": "retrieval and historical-outcome discrimination only",
            "sample_step_minutes": sampling_step,
            "sampled_timestamps": len(observations),
            "retrieved_neighborhood_size": RETRIEVED_NEIGHBORHOOD_SIZE,
            "random_baseline_size": RETRIEVED_NEIGHBORHOOD_SIZE,
            "random_seed": self.random_seed,
            "outcome_control_seed": self.random_seed,
            "outcome_control_method": (
                "Pair each retrieved state with a deterministic random non-retrieved eligible "
                "state at the same minute since open, widening to +/-5, +/-10, then +/-15 only "
                "when necessary, while preserving official-horizon opportunity."
            ),
            "outcome_horizons": list(OUTCOME_HORIZONS),
            "candidate_universe": (
                "Production eligibility: same symbol, prior session, strictly earlier timestamp, "
                "and within the configured time-of-day tolerance."
            ),
            "replay_session_start": session_start.isoformat(),
            "session_summary": {
                "averages": averages,
                "distributions": distributions,
                "outcome_discrimination": {
                    "aggregation_method": (
                        "Pooled selected historical outcomes across sampled replay timestamps; a "
                        "historical state selected at multiple timestamps remains one observation "
                        "per selection."
                    ),
                    "retrieved_selection_count": len(session_retrieved_outcomes),
                    "outcome_control_selection_count": sum(
                        selection.control_record is not None
                        for selection in session_control_selections
                    ),
                    "outcome_control_matching": _control_matching_summary(
                        session_control_selections
                    ),
                    "horizons": session_outcome_horizons,
                    "per_timestamp_difference_distributions": timestamp_outcome_differences,
                },
            },
            # Backward-compatible session fields from retrieval-diagnostics-v1.
            "mean_comparable_states": float(np.mean(match_counts)) if match_counts else 0.0,
            "mean_similarity_strength": averages["retrieved_mean_similarity"],
            "mean_match_stability": averages["match_set_jaccard_stability"],
            "weak_match_count": sum(int(item["weak_match_count"]) for item in observations),
            "insufficient_evidence_count": sum(
                bool(item["insufficient_evidence"]) for item in observations
            ),
            "observations": observations,
            "non_objective": (
                "This is a non-predictive retrieval and historical-outcome discrimination "
                "diagnostic. Similarity lift uses the unchanged eligible random baseline; outcomes "
                "use a separate session-time matched control. Neither is a profitability claim, "
                "forecast, optimization target, or trade decision."
            ),
        }


@dataclass(frozen=True)
class OutcomeControlSelection:
    retrieved: MemoryMatch
    control_record: MemoryRecord | None
    matching_method: str
    tolerance_minutes: int | None
    candidate_pool_size: int
    candidate_pool_sizes_by_tolerance: dict[int, int]
    unmatched_reason: str | None = None


@dataclass(frozen=True)
class _OutcomeRecordReference:
    record: MemoryRecord


def _deterministic_outcome_controls(
    retrieved: Sequence[MemoryMatch],
    candidates: Sequence[MemoryRecord],
    *,
    seed: int,
    state: MarketBehavioralState,
    session_start: pd.Timestamp,
    calendar: USEquityCalendar,
    opportunity_cache: dict[str, frozenset[str]] | None = None,
    official_minutes_cache: dict[str, pd.DatetimeIndex] | None = None,
) -> list[OutcomeControlSelection]:
    """Pair retrieved states with deterministic session-time matched controls.

    This consumes only already-eligible record metadata and official calendar time.
    It is deliberately independent of similarity scores and realized outcomes.
    """

    retrieved_ids = {match.record.record_id for match in retrieved}
    available = [
        record
        for record in candidates
        if record.record_id not in retrieved_ids
        and record.subject == state.symbol
        and record.session_key != state.session_date
        and _as_utc_timestamp(record.observed_at) < session_start
    ]
    used_ids: set[str] = set()
    selections: list[OutcomeControlSelection] = []
    cached_opportunities = opportunity_cache if opportunity_cache is not None else {}

    def opportunities(record: MemoryRecord) -> frozenset[str]:
        cached = cached_opportunities.get(record.record_id)
        if cached is None:
            cached = _official_horizon_opportunities(
                record,
                calendar,
                official_minutes_cache=official_minutes_cache,
            )
            cached_opportunities[record.record_id] = cached
        return cached

    for position, match in enumerate(retrieved, start=1):
        target = match.record
        target_minute = _record_minute(target)
        required_opportunities = opportunities(target)
        pools: dict[int, list[MemoryRecord]] = {}
        selected_pool: list[MemoryRecord] = []
        selected_tolerance: int | None = None

        for tolerance in OUTCOME_CONTROL_TOLERANCES:
            pool = [
                record
                for record in available
                if record.record_id not in used_ids
                and abs(_record_minute(record) - target_minute) <= tolerance
                and required_opportunities <= opportunities(record)
            ]
            pools[tolerance] = pool
            if pool:
                selected_pool = pool
                selected_tolerance = tolerance
                break

        pool_sizes = {tolerance: len(pools.get(tolerance, [])) for tolerance in OUTCOME_CONTROL_TOLERANCES}
        if selected_tolerance is None:
            selections.append(
                OutcomeControlSelection(
                    retrieved=match,
                    control_record=None,
                    matching_method="unmatched_after_deterministic_widening",
                    tolerance_minutes=None,
                    candidate_pool_size=0,
                    candidate_pool_sizes_by_tolerance=pool_sizes,
                    unmatched_reason=(
                        "No unused non-retrieved eligible state within +/-15 minutes preserved "
                        "all official fixed-horizon opportunities of the retrieved state."
                    ),
                )
            )
            continue

        context = (
            f"{seed}|outcome-control-v1|{state.symbol}|{state.session_date}|"
            f"{state.timestamp.isoformat()}|{position}|{target.record_id}|{selected_tolerance}"
        )

        def control_order(record: MemoryRecord) -> tuple[bytes, str]:
            digest = sha256(f"{context}|{record.record_id}".encode("utf-8")).digest()
            return digest, record.record_id

        control = min(selected_pool, key=control_order)
        used_ids.add(control.record_id)
        selections.append(
            OutcomeControlSelection(
                retrieved=match,
                control_record=control,
                matching_method=(
                    "exact_minutes_since_open"
                    if selected_tolerance == 0
                    else "widened_minutes_since_open"
                ),
                tolerance_minutes=selected_tolerance,
                candidate_pool_size=len(selected_pool),
                candidate_pool_sizes_by_tolerance=pool_sizes,
            )
        )

    return selections


def _official_horizon_opportunities(
    record: MemoryRecord,
    calendar: USEquityCalendar,
    *,
    official_minutes_cache: dict[str, pd.DatetimeIndex] | None = None,
) -> frozenset[str]:
    if not record.session_key:
        return frozenset()
    timestamp = _as_utc_timestamp(record.observed_at)
    session_key = str(record.session_key)
    official_minutes = (
        official_minutes_cache.get(session_key)
        if official_minutes_cache is not None
        else None
    )
    if official_minutes is None:
        official_minutes = calendar.expected_minutes(session_key)
        if official_minutes_cache is not None:
            official_minutes_cache[session_key] = official_minutes
    opportunities = {
        horizon
        for horizon in OUTCOME_HORIZONS
        if horizon.endswith("m")
        and timestamp + pd.Timedelta(minutes=int(horizon[:-1])) in official_minutes
    }
    if len(official_minutes) and timestamp < official_minutes[-1]:
        opportunities.add("remainder_of_session")
    return frozenset(opportunities)


def _record_minute(record: MemoryRecord) -> int:
    context = record.context or {}
    value = context.get("minute_of_session")
    if value is None:
        value = record.features.get("minute_of_session")
    if value is None:
        raise ValueError(f"outcome-control candidate {record.record_id} has no minute_of_session")
    return int(value)


def _serialize_outcome_control(selection: OutcomeControlSelection) -> dict[str, Any]:
    target = selection.retrieved.record
    control = selection.control_record
    target_minute = _record_minute(target)
    return {
        "retrieved_reference_id": target.record_id,
        "retrieved_timestamp": target.observed_at.isoformat(),
        "retrieved_session_date": target.session_key,
        "retrieved_minutes_since_open": target_minute,
        "control_reference_id": control.record_id if control is not None else None,
        "control_timestamp": control.observed_at.isoformat() if control is not None else None,
        "control_session_date": control.session_key if control is not None else None,
        "control_minutes_since_open": _record_minute(control) if control is not None else None,
        "minutes_since_open_difference": (
            _record_minute(control) - target_minute if control is not None else None
        ),
        "matching_method": selection.matching_method,
        "tolerance_minutes": selection.tolerance_minutes,
        "candidate_pool_size": selection.candidate_pool_size,
        "candidate_pool_sizes_by_tolerance": {
            str(tolerance): count
            for tolerance, count in selection.candidate_pool_sizes_by_tolerance.items()
        },
        "unmatched_reason": selection.unmatched_reason,
    }


def _control_matching_summary(
    selections: Sequence[OutcomeControlSelection],
) -> dict[str, Any]:
    matched = [selection for selection in selections if selection.control_record is not None]
    tolerance_counts = {
        str(tolerance): sum(selection.tolerance_minutes == tolerance for selection in matched)
        for tolerance in OUTCOME_CONTROL_TOLERANCES
    }
    pool_sizes = [selection.candidate_pool_size for selection in matched]
    return {
        "method": "deterministic_pairwise_minutes_since_open",
        "tolerance_sequence_minutes": list(OUTCOME_CONTROL_TOLERANCES),
        "requested_count": len(selections),
        "matched_count": len(matched),
        "unmatched_count": len(selections) - len(matched),
        "tolerance_used_counts": tolerance_counts,
        "candidate_pool_size": {
            "minimum": min(pool_sizes) if pool_sizes else None,
            "median": float(np.median(pool_sizes)) if pool_sizes else None,
            "maximum": max(pool_sizes) if pool_sizes else None,
        },
        "unmatched_reasons": dict(
            sorted(
                Counter(
                    selection.unmatched_reason
                    for selection in selections
                    if selection.unmatched_reason is not None
                ).items()
            )
        ),
    }


def _deterministic_random_baseline(
    candidates: Sequence[MemoryRecord],
    *,
    size: int,
    seed: int,
    state: MarketBehavioralState,
) -> list[MemoryRecord]:
    """Select a stable hash-ranked sample without replacement from candidates."""

    context = f"{seed}|{state.symbol}|{state.session_date}|{state.timestamp.isoformat()}"

    def random_order(record: MemoryRecord) -> tuple[bytes, str]:
        digest = sha256(f"{context}|{record.record_id}".encode("utf-8")).digest()
        return digest, record.record_id

    return sorted(candidates, key=random_order)[: min(max(0, size), len(candidates))]


def _assert_causal_candidate_universe(
    candidates: Sequence[MemoryRecord],
    *,
    state: MarketBehavioralState,
    session_start: pd.Timestamp,
) -> None:
    invalid = [
        record.record_id
        for record in candidates
        if record.subject != state.symbol
        or record.session_key == state.session_date
        or _as_utc_timestamp(record.observed_at) >= session_start
    ]
    if invalid:
        raise ValueError(
            "retrieval candidate pool violated the replay-session causal boundary: "
            + ", ".join(invalid[:3])
        )


def _serialize_match(match: MemoryMatch, *, position: int) -> dict[str, Any]:
    return {
        "selection_position": position,
        "reference_id": match.record.record_id,
        "symbol": match.record.subject,
        "timestamp": match.record.observed_at.isoformat(),
        "session_date": match.record.session_key,
        "similarity": match.similarity,
        "supported_weight": match.supported_weight,
        "status": match.status,
    }


def _similarities(matches: Sequence[MemoryMatch]) -> list[float]:
    return [float(match.similarity) for match in matches if match.similarity is not None]


def _mean(values: Sequence[float]) -> float | None:
    return float(np.mean(values)) if values else None


def _maximum(values: Sequence[float]) -> float | None:
    return max(values) if values else None


def _difference(left: float | None, right: float | None) -> float | None:
    return left - right if left is not None and right is not None else None


def _relative_lift(retrieved: float | None, baseline: float | None) -> float | None:
    if retrieved is None or baseline is None or baseline == 0:
        return None
    return (retrieved - baseline) / baseline


def _percentile_rank(value: float | None, distribution: Sequence[float]) -> float | None:
    if value is None or not distribution:
        return None
    return 100.0 * sum(candidate <= value for candidate in distribution) / len(distribution)


def _jaccard(current: set[str], previous: set[str] | None) -> float | None:
    if previous is None:
        return None
    union = current | previous
    return len(current & previous) / len(union) if union else 1.0


def _distribution(values: Sequence[float | int | None]) -> dict[str, float | int | None]:
    finite = np.asarray(
        [float(value) for value in values if value is not None and np.isfinite(float(value))],
        dtype=float,
    )
    if finite.size == 0:
        return {
            "count": 0,
            "mean": None,
            "standard_deviation": None,
            "minimum": None,
            "p25": None,
            "median": None,
            "p75": None,
            "maximum": None,
        }
    return {
        "count": int(finite.size),
        "mean": float(np.mean(finite)),
        "standard_deviation": float(np.std(finite)),
        "minimum": float(np.min(finite)),
        "p25": float(np.percentile(finite, 25)),
        "median": float(np.percentile(finite, 50)),
        "p75": float(np.percentile(finite, 75)),
        "maximum": float(np.max(finite)),
    }


def _directional_consensus(
    summary: dict[str, Any],
    *,
    retrieved_match_count: int,
) -> dict[str, Any]:
    return {
        "retrieved_match_count": retrieved_match_count,
        "available_retrieved_outcome_count": int(summary.get("sample_count", 0)),
        "positive_forward_return_fraction": summary.get("positive_return_frequency"),
        "mean_retrieved_forward_return": summary.get("forward_return_mean"),
        "non_predictive_note": (
            "This is the observed positive-return fraction within retrieved historical matches, "
            "not a forecast for the replay timestamp."
        ),
    }


def _as_utc_timestamp(value: object) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
