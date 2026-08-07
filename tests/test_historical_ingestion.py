from __future__ import annotations

from collections.abc import Iterator
from datetime import date

import pandas as pd
import pytest

from neraium_trading.data.calendar import USEquityCalendar
from neraium_trading.data.ingestion import HistoricalDataIngestor
from neraium_trading.data.providers import (
    HistoricalBarsRequest,
    HistoricalMinuteBarProvider,
    ProviderMetadata,
    ProviderPage,
)
from neraium_trading.data.quality import MarketDataQualityValidator
from neraium_trading.data.schema import MarketDataValidationError, validate_bars
from neraium_trading.data.store import ParquetMarketStore


class DeterministicProvider(HistoricalMinuteBarProvider):
    def __init__(self, pages: list[pd.DataFrame], *, fail_after: int | None = None, adjustment: str = "adjusted") -> None:
        self.pages = pages
        self.fail_after = fail_after
        self.adjustment = adjustment

    @property
    def metadata(self) -> ProviderMetadata:
        return ProviderMetadata("fixture", "Offline fixture", True, True, True, (), "none")

    def configuration_status(self) -> dict[str, object]:
        return {"configured": True, **self.metadata.to_dict()}

    def iter_pages(self, request: HistoricalBarsRequest, *, cursor: str | None = None) -> Iterator[ProviderPage]:
        start = int(cursor or 0)
        for index in range(start, len(self.pages)):
            if self.fail_after is not None and index >= self.fail_after:
                raise RuntimeError("deterministic interruption")
            frame = self.pages[index].copy()
            frame["symbol"] = request.symbol
            frame["source"] = "fixture"
            frame["adjustment_status"] = self.adjustment
            frame["data_kind"] = "real"
            canonical, _ = validate_bars(frame, regular_session_only=False)
            next_cursor = str(index + 1) if index + 1 < len(self.pages) else None
            yield ProviderPage(canonical, next_cursor, f"fixture-{index}", len(frame), 0)


def _bars(session: str, start: int, count: int) -> pd.DataFrame:
    minutes = USEquityCalendar().expected_minutes(session)[start : start + count]
    values = [100 + (start + index) * 0.01 for index in range(count)]
    return pd.DataFrame({
        "timestamp": minutes,
        "open": values,
        "high": [value + 0.1 for value in values],
        "low": [value - 0.1 for value in values],
        "close": [value + 0.02 for value in values],
        "volume": [1000 + index for index in range(count)],
    })


def test_interrupted_download_resumes_and_reingestion_is_idempotent(tmp_path) -> None:
    store = ParquetMarketStore(tmp_path)
    ingestor = HistoricalDataIngestor(store)
    request = HistoricalBarsRequest("NVDA", date(2024, 3, 11), date(2024, 3, 11))
    pages = [_bars("2024-03-11", 0, 195), _bars("2024-03-11", 195, 195)]
    with pytest.raises(RuntimeError, match="interruption"):
        ingestor.ingest(DeterministicProvider(pages, fail_after=1), request)
    assert store.count_bars(symbols=["NVDA"]) == 195
    completed = ingestor.ingest(DeterministicProvider(pages), request)
    assert completed["status"] == "complete"
    assert completed["pages_completed"] == 2
    assert completed["quality_status"] == "usable"
    assert store.count_bars(symbols=["NVDA"]) == 390
    repeated = ingestor.ingest(DeterministicProvider(pages), request, resume=False, refresh=True)
    assert repeated["rows_inserted"] == 0
    assert store.count_bars(symbols=["NVDA"]) == 390


def test_official_calendar_early_close_holiday_dst_and_missing_intervals() -> None:
    calendar = USEquityCalendar()
    assert len(calendar.expected_minutes("2024-11-29")) == 210
    assert calendar.sessions("2024-07-04", "2024-07-04") == []
    frame = _bars("2024-11-29", 0, 209).assign(
        symbol="NVDA", source="fixture", adjustment_status="adjusted", data_kind="real"
    )
    report = MarketDataQualityValidator(calendar).inspect(
        frame, symbol="NVDA", start_date="2024-11-29", end_date="2024-11-29"
    )
    assert report.status == "limited"
    assert next(issue for issue in report.issues if issue.code == "missing_intervals").count == 1
    unordered = MarketDataQualityValidator(calendar).inspect(frame.iloc[::-1], symbol="NVDA")
    assert any(issue.code == "out_of_order" for issue in unordered.issues)
    with pytest.raises(MarketDataValidationError, match="official XNYS"):
        validate_bars(pd.concat([frame, frame.iloc[[-1]].assign(timestamp=pd.Timestamp("2024-11-29T18:00:00Z"))]))

    before, _ = validate_bars(_bars("2024-03-08", 0, 1).assign(symbol="NVDA"))
    after, _ = validate_bars(_bars("2024-03-11", 0, 1).assign(symbol="NVDA"))
    assert before["timestamp"].iloc[0].hour == 14
    assert after["timestamp"].iloc[0].hour == 13


def test_store_rejects_mixed_adjustment_or_synthetic_identity(tmp_path) -> None:
    store = ParquetMarketStore(tmp_path)
    adjusted = _bars("2024-03-11", 0, 1).assign(
        symbol="NVDA", source="fixture", adjustment_status="adjusted", data_kind="real"
    )
    store.upsert_bars(adjusted)
    with pytest.raises(MarketDataValidationError, match="differently adjusted"):
        store.upsert_bars(adjusted.assign(timestamp=USEquityCalendar().expected_minutes("2024-03-11")[1], adjustment_status="unadjusted"))
    with pytest.raises(MarketDataValidationError, match="real and synthetic"):
        store.upsert_bars(adjusted.assign(timestamp=USEquityCalendar().expected_minutes("2024-03-11")[1], data_kind="synthetic"))


def test_malformed_provider_bar_never_enters_store(tmp_path) -> None:
    store = ParquetMarketStore(tmp_path)
    request = HistoricalBarsRequest("NVDA", date(2024, 3, 11), date(2024, 3, 11))
    malformed = _bars("2024-03-11", 0, 1).assign(high=90.0)
    with pytest.raises(MarketDataValidationError, match="high must"):
        HistoricalDataIngestor(store).ingest(DeterministicProvider([malformed]), request)
    assert store.count_bars(symbols=["NVDA"]) == 0


def test_legacy_year_partition_is_read_and_migrated_on_incremental_write(tmp_path) -> None:
    legacy = tmp_path / "bars" / "symbol=NVDA" / "year=2024" / "part-000.parquet"
    legacy.parent.mkdir(parents=True)
    first = _bars("2024-03-11", 0, 1).assign(symbol="NVDA")
    first.to_parquet(legacy, index=False)
    store = ParquetMarketStore(tmp_path)
    store.write_metadata({"is_synthetic": True})
    assert store.coverage()[0]["data_kinds"] == "synthetic"
    second = _bars("2024-03-11", 1, 1).assign(
        symbol="NVDA", source="synthetic", adjustment_status="unknown", data_kind="synthetic"
    )
    store.upsert_bars(second)
    assert not legacy.exists()
    assert store.count_bars(symbols=["NVDA"]) == 2
    assert (tmp_path / "bars" / "symbol=NVDA" / "year=2024" / "month=03" / "part-000.parquet").exists()
