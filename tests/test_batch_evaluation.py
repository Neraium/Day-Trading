from __future__ import annotations

import json
import re
from typing import Any

import pytest

from neraium_trading.batch_evaluation import BatchRetrievalEvaluator
from neraium_trading.cli import main, parser
from neraium_trading.evaluation import RETRIEVED_NEIGHBORHOOD_SIZE
from neraium_trading.outcomes import OUTCOME_HORIZONS, compare_outcome_groups


class _Calendar:
    def __init__(self, sessions: list[str]) -> None:
        self._sessions = sessions

    def sessions(self, start, end) -> list[str]:
        return list(self._sessions)


class _Evaluator:
    def __init__(self, reports: dict[tuple[str, str], dict[str, Any] | Exception]) -> None:
        self.reports = reports
        self.calls: list[tuple[str, str, int]] = []

    def evaluate(self, symbol: str, session_date: str, *, step: int = 15) -> dict[str, Any]:
        self.calls.append((symbol, session_date, step))
        result = self.reports[(symbol, session_date)]
        if isinstance(result, Exception):
            raise result
        return result


def test_batch_aggregation_and_directional_consensus_are_deterministic() -> None:
    sessions = ["2026-06-01", "2026-06-02"]
    reports = {
        ("NVDA", sessions[0]): _session_report(
            difference=0.02,
            paired_count=2,
            retrieved_frequency=0.75,
            control_frequency=0.5,
            retrieved_mfe=0.04,
            control_mfe=0.03,
            retrieved_mae=-0.02,
            control_mae=-0.03,
            consensus=0.75,
            retrieved_mean=0.03,
        ),
        ("NVDA", sessions[1]): _session_report(
            difference=-0.01,
            paired_count=1,
            retrieved_frequency=0.25,
            control_frequency=0.5,
            retrieved_mfe=0.02,
            control_mfe=0.03,
            retrieved_mae=-0.04,
            control_mae=-0.03,
            consensus=0.25,
            retrieved_mean=-0.02,
        ),
    }
    evaluator = _Evaluator(reports)
    batch = BatchRetrievalEvaluator(evaluator, calendar=_Calendar(sessions))

    progress_events: list[dict[str, object]] = []
    first = batch.evaluate(["nvda", "NVDA"], sessions[0], sessions[-1])
    second = batch.evaluate(
        ["nvda", "NVDA"],
        sessions[0],
        sessions[-1],
        progress=progress_events.append,
    )

    assert first == second
    assert progress_events[0] == {"event": "start", "total": 2}
    assert first["sample_step_minutes"] == 15
    assert first["symbols"] == ["NVDA"]
    assert first["symbol_session_pairs_attempted"] == 2
    assert first["symbol_session_pairs_completed"] == 2
    assert "observations" not in first

    five_minute = first["horizons"]["5m"]
    assert five_minute["sessions_attempted"] == 2
    assert five_minute["sessions_completed"] == 2
    assert five_minute["comparable_sessions"] == 2
    assert five_minute["total_paired_observations"] == 3
    assert five_minute["mean_retrieved_minus_control_forward_return"] == pytest.approx(0.005)
    assert five_minute["median_retrieved_minus_control_forward_return"] == pytest.approx(0.005)
    assert five_minute["session_level_difference_p25"] == pytest.approx(-0.0025)
    assert five_minute["session_level_difference_p75"] == pytest.approx(0.0125)
    assert five_minute["sessions_retrieved_mean_return_beat_control_percentage"] == 50.0
    assert five_minute["average_retrieved_positive_return_frequency"] == 0.5
    assert five_minute["average_control_positive_return_frequency"] == 0.5
    assert five_minute["retrieved_minus_control_positive_return_frequency_difference"] == 0.0
    assert five_minute["average_retrieved_mfe"] == pytest.approx(0.03)
    assert five_minute["average_control_mfe"] == 0.03
    assert five_minute["retrieved_minus_control_mfe_difference"] == pytest.approx(0.0)
    assert five_minute["average_retrieved_mae"] == pytest.approx(-0.03)
    assert five_minute["average_control_mae"] == -0.03
    assert five_minute["retrieved_minus_control_mae_difference"] == pytest.approx(0.0)
    assert first["per_symbol"]["NVDA"]["horizons"]["5m"] == five_minute

    consensus = first["directional_consensus"]["horizons"]["5m"]
    assert consensus["timestamps_evaluated"] == 2
    assert consensus["timestamps_with_retrieved_outcomes"] == 2
    assert consensus["average_positive_consensus"] == 0.5
    assert consensus["pearson_correlation_with_mean_retrieved_forward_return"] == pytest.approx(1.0)
    assert consensus["below_50_percent_positive_consensus"]["timestamp_count"] == 1
    assert consensus["at_least_50_percent_positive_consensus"]["timestamp_count"] == 1


def test_batch_records_failed_session_and_continues() -> None:
    sessions = ["2026-06-01", "2026-06-02", "2026-06-03"]
    reports: dict[tuple[str, str], dict[str, Any] | Exception] = {
        ("AMD", sessions[0]): _session_report(difference=0.01),
        ("AMD", sessions[1]): ValueError("missing replay bars"),
        ("AMD", sessions[2]): _session_report(difference=0.03),
    }
    evaluator = _Evaluator(reports)

    result = BatchRetrievalEvaluator(evaluator, calendar=_Calendar(sessions)).evaluate(
        ["AMD"],
        sessions[0],
        sessions[-1],
        step=30,
    )

    assert evaluator.calls == [("AMD", session, 30) for session in sessions]
    assert result["symbol_session_pairs_attempted"] == 3
    assert result["symbol_session_pairs_completed"] == 2
    assert result["failed_session_count"] == 1
    assert result["errors"] == [
        {
            "symbol": "AMD",
            "session_date": "2026-06-02",
            "error_type": "ValueError",
            "message": "missing replay bars",
        }
    ]
    assert result["horizons"]["15m"]["sessions_completed"] == 2
    assert result["per_symbol"]["AMD"]["failed_sessions"] == 1


def test_batch_progress_increments_after_failures() -> None:
    sessions = ["2026-06-01", "2026-06-02"]
    evaluator = _Evaluator(
        {
            ("AMD", sessions[0]): ValueError("missing replay bars"),
            ("AMD", sessions[1]): _session_report(difference=0.03),
        }
    )
    progress_events: list[dict[str, object]] = []

    BatchRetrievalEvaluator(evaluator, calendar=_Calendar(sessions)).evaluate(
        ["AMD"],
        sessions[0],
        sessions[-1],
        progress=progress_events.append,
    )

    pair_events = [event for event in progress_events if event["event"] == "pair"]
    assert [event["completed"] for event in pair_events] == [1, 2]
    assert [event["status"] for event in pair_events] == ["failed", "completed"]


def test_evaluate_batch_cli_keeps_json_on_stdout_and_progress_on_stderr(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    sessions = ["2026-06-05", "2026-06-08"]
    batch = BatchRetrievalEvaluator(
        _Evaluator(
            {
                ("NVDA", sessions[0]): ValueError("missing replay bars"),
                ("NVDA", sessions[1]): _session_report(difference=0.01),
            }
        ),
        calendar=_Calendar(sessions),
    )

    class Service:
        def __init__(self, config: object) -> None:
            pass

        def batch_evaluator(self) -> BatchRetrievalEvaluator:
            return batch

    monkeypatch.setattr("neraium_trading.cli.NeraiumTradingService", Service)

    main(
        [
            "evaluate-batch",
            "--symbols",
            "NVDA",
            "--start",
            "2026-06-05",
            "--end",
            "2026-06-08",
        ]
    )

    captured = capsys.readouterr()
    output = json.loads(captured.out)
    progress_lines = captured.err.splitlines()

    assert output["symbol_session_pairs_attempted"] == 2
    assert "[1/2]" not in captured.out
    assert len(progress_lines) == 2
    assert re.fullmatch(
        r"\[1/2\] NVDA 2026-06-05 \| failed \| 50\.0% \| "
        r"elapsed \d{2}:\d{2}:\d{2} \| ETA \d{2}:\d{2}:\d{2}",
        progress_lines[0],
    )
    assert "[2/2] NVDA 2026-06-08 | completed | 100.0%" in progress_lines[1]
    assert progress_lines[1].endswith("ETA 00:00:00")


def test_evaluate_batch_cli_accepts_symbol_list_and_defaults_to_step_15() -> None:
    args = parser().parse_args(
        [
            "evaluate-batch",
            "--symbols",
            "NVDA",
            "TSLA",
            "AMD",
            "--start",
            "2026-06-01",
            "--end",
            "2026-08-06",
        ]
    )

    assert args.command == "evaluate-batch"
    assert args.symbols == ["NVDA", "TSLA", "AMD"]
    assert args.step == 15


def test_difference_observation_count_is_actual_paired_count() -> None:
    retrieved = [_outcome(0.02), _outcome(-0.01)]
    controls = [_outcome(0.01), _outcome(-0.02)]

    comparison = compare_outcome_groups(retrieved, controls, horizons=("5m",))["5m"]

    assert comparison["paired_comparable_count"] == 2
    assert comparison["differences"]["observation_count"] == 2
    assert comparison["differences"]["paired_forward_return_distribution"]["count"] == 2


def test_batch_wrapper_preserves_production_retrieval_behavior(demo_service) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    evaluator = demo_service.evaluator()

    class VerifyingEvaluator:
        calls = 0

        def evaluate(self, symbol: str, date: str, *, step: int = 15) -> dict[str, Any]:
            self.calls += 1
            report = evaluator.evaluate(symbol, date, step=step)
            for observation in report["observations"]:
                state = replay.state_at(symbol, date, observation["sample_index"])
                production = replay.memory.retrieve(
                    state,
                    limit=RETRIEVED_NEIGHBORHOOD_SIZE,
                )
                assert [
                    (item["reference_id"], item["similarity"])
                    for item in observation["retrieved_neighborhood"]
                ] == [
                    (match.record.record_id, match.similarity)
                    for match in production.matches
                ]
            return report

    verifying = VerifyingEvaluator()
    result = BatchRetrievalEvaluator(
        verifying,
        calendar=_Calendar([session_date]),
    ).evaluate(["NVDA"], session_date, session_date, step=390)

    assert verifying.calls == 1
    assert result["symbol_session_pairs_completed"] == 1
    assert "observations" not in result


def _session_report(
    *,
    difference: float,
    paired_count: int = 2,
    retrieved_frequency: float = 0.75,
    control_frequency: float = 0.5,
    retrieved_mfe: float = 0.04,
    control_mfe: float = 0.03,
    retrieved_mae: float = -0.02,
    control_mae: float = -0.03,
    consensus: float = 0.75,
    retrieved_mean: float = 0.03,
) -> dict[str, Any]:
    horizons = {
        horizon: {
            "paired_comparable_count": paired_count,
            "paired_excursion_count": paired_count,
            "retrieved": {
                "positive_return_frequency": retrieved_frequency,
                "mean_maximum_favorable_excursion": retrieved_mfe,
                "mean_maximum_adverse_excursion": retrieved_mae,
            },
            "outcome_control": {
                "positive_return_frequency": control_frequency,
                "mean_maximum_favorable_excursion": control_mfe,
                "mean_maximum_adverse_excursion": control_mae,
            },
            "differences": {"mean_forward_return": difference},
        }
        for horizon in OUTCOME_HORIZONS
    }
    observation_horizons = {
        horizon: {"differences": {"mean_forward_return": difference}}
        for horizon in OUTCOME_HORIZONS
    }
    directional_consensus = {
        horizon: {
            "positive_forward_return_fraction": consensus,
            "mean_retrieved_forward_return": retrieved_mean,
        }
        for horizon in OUTCOME_HORIZONS
    }
    return {
        "session_summary": {"outcome_discrimination": {"horizons": horizons}},
        "observations": [
            {
                "outcome_discrimination": {"horizons": observation_horizons},
                "directional_consensus": directional_consensus,
            }
        ],
    }


def _outcome(forward_return: float) -> dict[str, Any]:
    return {
        "status": "observed",
        "windows": {
            "5m": {
                "available": True,
                "forward_return_complete": True,
                "excursion_path_complete": True,
                "path_coverage": 1.0,
                "forward_return": forward_return,
                "maximum_favorable_movement": max(forward_return, 0.01),
                "maximum_adverse_movement": min(forward_return, -0.01),
            }
        },
    }
