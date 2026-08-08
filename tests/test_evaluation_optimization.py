from __future__ import annotations

import json
from typing import Any

import numpy as np
import pandas as pd

from neraium_trading.batch_evaluation import BatchRetrievalEvaluator
from neraium_trading.outcomes import HistoricalOutcomeCalculator


class _Calendar:
    def __init__(self, sessions: list[str]) -> None:
        self._sessions = sessions

    def sessions(self, start, end) -> list[str]:
        return list(self._sessions)


def test_indexed_candidates_exactly_match_legacy_filter_and_reuse_records(
    demo_service,
) -> None:
    replay = demo_service.replay_engine()
    repository = replay.memory.repository
    session_date = replay.dates("NVDA")[-1]

    for index in (0, 120, 360):
        state = replay.state_at("NVDA", session_date, index)
        timestamp = pd.Timestamp(state.timestamp)
        frame = repository.frame
        eligible = frame[
            (frame["symbol"] == state.symbol)
            & (frame["timestamp"] < timestamp)
            & (frame["session_date"] != state.session_date)
            & ((frame["minute_of_session"] - state.minutes_since_open).abs() <= 60)
        ]
        expected = [repository._record(row) for _, row in eligible.iterrows()]
        actual = repository.candidates_for(state)

        assert [record.model_dump() for record in actual] == [
            record.model_dump() for record in expected
        ]

    first = repository.candidates_for(state)
    second = repository.candidates_for(state)
    assert len(first) == len(second)
    assert all(left is right for left, right in zip(first, second, strict=True))


def test_compact_session_and_incremental_batch_are_exactly_equivalent_to_full_report(
    demo_service,
) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    evaluator = demo_service.evaluator()
    full = evaluator.evaluate("NVDA", session_date, step=120)
    compact = evaluator.evaluate_for_batch("NVDA", session_date, step=120)
    projected = {
        "session_summary": {
            "outcome_discrimination": {
                "horizons": full["session_summary"]["outcome_discrimination"][
                    "horizons"
                ]
            }
        },
        "observations": [
            {
                "outcome_discrimination": {
                    "horizons": observation["outcome_discrimination"]["horizons"]
                },
                "directional_consensus": observation["directional_consensus"],
            }
            for observation in full["observations"]
        ],
    }

    assert compact == projected
    assert "retrieved_neighborhood" not in json.dumps(compact)
    assert len(json.dumps(compact)) < len(json.dumps(full))

    class CompactResult:
        @staticmethod
        def evaluate_for_batch(symbol: str, date: str, *, step: int = 15) -> dict[str, Any]:
            return compact

        @staticmethod
        def evaluate(symbol: str, date: str, *, step: int = 15) -> dict[str, Any]:
            raise AssertionError("batch should use the compact evaluator path")

    class FullResult:
        @staticmethod
        def evaluate(symbol: str, date: str, *, step: int = 15) -> dict[str, Any]:
            return full

    calendar = _Calendar([session_date])
    optimized = BatchRetrievalEvaluator(CompactResult(), calendar=calendar).evaluate(
        ["NVDA"], session_date, session_date, step=120
    )
    reference = BatchRetrievalEvaluator(FullResult(), calendar=calendar).evaluate(
        ["NVDA"], session_date, session_date, step=120
    )
    assert optimized == reference


def test_indexed_outcomes_exactly_match_timestamp_scan_semantics(demo_service) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    state = replay.state_at("NVDA", session_date, 120)
    matches = replay.memory.retrieve(state).matches[:4]

    class ScanningOutcomeCalculator(HistoricalOutcomeCalculator):
        def _position(
            self,
            symbol: str,
            session_key: str,
            timestamp: pd.Timestamp,
            frame: pd.DataFrame,
        ) -> int | None:
            positions = np.flatnonzero(frame["timestamp"].eq(timestamp).to_numpy())
            return int(positions[0]) if positions.size else None

    scanning = ScanningOutcomeCalculator(replay.features, replay.config.outcome_windows)
    for match in matches:
        indexed = replay.outcomes.for_match(match)
        assert indexed == scanning.for_match(match)
        assert replay.outcomes.for_match(match) is indexed
