from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from neraium_intelligence import MemoryMatch, MemoryRecord
from neraium_trading.data.calendar import USEquityCalendar
from neraium_trading.outcomes import HistoricalOutcomeCalculator, compare_outcome_groups


def test_historical_outcomes_use_bars_after_the_match() -> None:
    start = datetime(2024, 3, 1, 15, 0, tzinfo=UTC)
    closes = [100, 101, 99, 102, 103, 104, 102]
    frame = pd.DataFrame(
        {
            "symbol": "NVDA",
            "session_date": "2024-03-01",
            "timestamp": [start + timedelta(minutes=index) for index in range(len(closes))],
            "close": closes,
            "high": [value + 0.5 for value in closes],
            "low": [value - 0.5 for value in closes],
            "vwap": [100.2] * len(closes),
            "opening_range_high": [102.5] * len(closes),
            "opening_range_low": [98.5] * len(closes),
        }
    )
    match = MemoryMatch(
        record=MemoryRecord(
            record_id="match",
            subject="NVDA",
            observed_at=start,
            session_key="2024-03-01",
            features={},
        ),
        similarity=0.8,
        status="comparable",
        supported_weight=1.0,
        components=[],
    )
    outcome = HistoricalOutcomeCalculator(frame, windows=[5]).for_match(match)["windows"]["5m"]
    assert outcome["forward_return"] == pytest.approx(0.04)
    assert outcome["maximum_favorable_movement"] == pytest.approx(0.045)
    assert outcome["maximum_adverse_movement"] == pytest.approx(-0.015)
    assert outcome["opening_range_high_broken"] is True


def test_endpoint_returns_remain_available_when_interior_path_is_incomplete() -> None:
    start = datetime(2024, 3, 1, 15, 0, tzinfo=UTC)
    timestamps = [start + timedelta(minutes=index) for index in (0, 1, 2, 4, 5, 6)]
    frame = pd.DataFrame(
        {
            "symbol": "NVDA",
            "session_date": "2024-03-01",
            "timestamp": timestamps,
            "close": [100, 101, 102, 103, 104, 105],
            "high": [101, 102, 103, 104, 105, 106],
            "low": [99, 100, 101, 102, 103, 104],
            "vwap": [100] * 6,
            "opening_range_high": [103] * 6,
            "opening_range_low": [98] * 6,
        }
    )
    match = MemoryMatch(
        record=MemoryRecord(
            record_id="incomplete-match",
            subject="NVDA",
            observed_at=start,
            session_key="2024-03-01",
            features={},
        ),
        similarity=0.8,
        status="comparable",
        supported_weight=1.0,
        components=[],
    )

    outcome = HistoricalOutcomeCalculator(frame, windows=[5, 15]).for_match(match)
    five_minute = outcome["windows"]["5m"]
    assert five_minute["available"] is True
    assert five_minute["forward_return_complete"] is True
    assert five_minute["forward_return"] == pytest.approx(0.04)
    assert five_minute["excursion_path_complete"] is False
    assert five_minute["path_observation_count"] == 4
    assert five_minute["path_expected_observation_count"] == 5
    assert five_minute["path_coverage"] == pytest.approx(0.8)
    assert five_minute["maximum_favorable_movement"] is None
    assert five_minute["maximum_adverse_movement"] is None
    assert "interior path gaps" in five_minute["note"]
    assert outcome["windows"]["15m"]["available"] is False
    assert "stored session ended" in outcome["windows"]["15m"]["note"]
    assert outcome["windows"]["remainder_of_session"]["available"] is False

    comparison = compare_outcome_groups([outcome], [outcome], horizons=["5m"])["5m"]
    assert comparison["retrieved"]["requested_count"] == 1
    assert comparison["retrieved_available_count"] == 1
    assert comparison["control_available_count"] == 1
    assert comparison["paired_comparable_count"] == 1
    assert comparison["retrieved"]["observation_count"] == 1
    assert comparison["retrieved"]["median_forward_return"] == pytest.approx(0.04)
    assert comparison["paired_excursion_count"] == 0
    assert comparison["excursion_excluded_count"] == 1
    assert comparison["retrieved"]["median_maximum_favorable_excursion"] is None
    assert comparison["differences"]["median_forward_return"] == pytest.approx(0.0)


def test_session_close_return_uses_final_observation_despite_interior_gap() -> None:
    session_date = "2024-03-01"
    official_minutes = USEquityCalendar().expected_minutes(session_date)
    current_timestamp = official_minutes[-6]
    timestamps = [current_timestamp, *official_minutes[-5:]]
    timestamps.remove(official_minutes[-3])
    closes = [100.0, 101.0, 102.0, 104.0, 105.0]
    frame = pd.DataFrame(
        {
            "symbol": "NVDA",
            "session_date": session_date,
            "timestamp": timestamps,
            "close": closes,
            "high": [value + 0.5 for value in closes],
            "low": [value - 0.5 for value in closes],
            "vwap": [100.0] * len(closes),
            "opening_range_high": [103.0] * len(closes),
            "opening_range_low": [98.0] * len(closes),
        }
    )
    match = MemoryMatch(
        record=MemoryRecord(
            record_id="close-gap-match",
            subject="NVDA",
            observed_at=current_timestamp.to_pydatetime(),
            session_key=session_date,
            features={},
        ),
        similarity=0.8,
        status="comparable",
        supported_weight=1.0,
        components=[],
    )

    windows = HistoricalOutcomeCalculator(frame, windows=[5]).for_match(match)["windows"]
    for horizon in ("5m", "remainder_of_session"):
        window = windows[horizon]
        assert window["available"] is True
        assert window["forward_return_complete"] is True
        assert window["forward_return"] == pytest.approx(0.05)
        assert window["excursion_path_complete"] is False
        assert window["path_coverage"] == pytest.approx(0.8)
        assert window["maximum_favorable_movement"] is None
        assert window["maximum_adverse_movement"] is None


def test_outcome_discrimination_reports_requested_statistics_and_differences() -> None:
    def observed(forward_return: float, favorable: float, adverse: float) -> dict:
        return {
            "status": "observed",
            "windows": {
                "5m": {
                    "available": True,
                    "forward_return": forward_return,
                    "maximum_favorable_movement": favorable,
                    "maximum_adverse_movement": adverse,
                }
            },
        }

    comparison = compare_outcome_groups(
        [observed(0.02, 0.04, -0.01), observed(0.04, 0.06, -0.03)],
        [observed(-0.01, 0.01, -0.04), observed(0.01, 0.03, -0.02)],
        horizons=["5m"],
    )["5m"]

    assert comparison["retrieved"]["observation_count"] == 2
    assert comparison["retrieved"]["median_forward_return"] == pytest.approx(0.03)
    assert comparison["retrieved"]["mean_forward_return"] == pytest.approx(0.03)
    assert comparison["retrieved"]["forward_return_p25"] == pytest.approx(0.025)
    assert comparison["retrieved"]["forward_return_p75"] == pytest.approx(0.035)
    assert comparison["retrieved"]["positive_return_frequency"] == 1.0
    assert comparison["retrieved"]["median_maximum_favorable_excursion"] == pytest.approx(0.05)
    assert comparison["retrieved"]["median_maximum_adverse_excursion"] == pytest.approx(-0.02)
    assert comparison["differences"]["median_forward_return"] == pytest.approx(0.03)
    assert comparison["differences"]["positive_return_frequency"] == pytest.approx(0.5)


def test_evidence_package_contains_support_contradictions_unknowns_and_outcomes(demo_service) -> None:
    replay = demo_service.replay_engine()
    date = replay.dates("NVDA")[-1]
    first = replay.snapshot("NVDA", date, 75).evidence_package
    second = replay.snapshot("NVDA", date, 75).evidence_package
    assert first["id"] == second["id"]
    assert first["historical_comparisons"]
    assert first["historical_comparisons"][0]["historical_outcomes"]["status"] == "observed"
    assert first["supporting_evidence"]
    assert first["unknowns"]
    assert first["limitations"]
    assert first["data_quality"]["is_synthetic"] is True
    assert first["confidence"]["outcome_direction"]["level"] == "unknown"
    serialized = str(first).lower()
    assert "buy nvda" not in serialized
    assert "probability nvda" not in serialized
