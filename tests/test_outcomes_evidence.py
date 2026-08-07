from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from neraium_intelligence import MemoryMatch, MemoryRecord
from neraium_trading.outcomes import HistoricalOutcomeCalculator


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

