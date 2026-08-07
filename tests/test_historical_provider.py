from __future__ import annotations

from datetime import date

import httpx
import pandas as pd
import pytest

from neraium_trading.data.providers import (
    HistoricalBarsRequest,
    PolygonHistoricalProvider,
    ProviderConfigurationError,
)


def _aggregate(timestamp: str, *, close: float = 100.5) -> dict[str, object]:
    return {
        "t": int(pd.Timestamp(timestamp).timestamp() * 1000),
        "o": 100.0,
        "h": 101.0,
        "l": 99.5,
        "c": close,
        "v": 1200,
        "vw": 100.4,
        "n": 42,
    }


def test_polygon_pagination_conversion_adjustment_and_duplicates() -> None:
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(request)
        if request.url.path.endswith("/page-2"):
            return httpx.Response(200, json={
                "status": "OK",
                "request_id": "second",
                "results": [_aggregate("2024-03-11T13:32:00Z")],
            })
        first = _aggregate("2024-03-11T13:30:00Z")
        return httpx.Response(200, json={
            "status": "OK",
            "request_id": "first",
            "results": [first, first, _aggregate("2024-03-11T13:31:00Z")],
            "next_url": "https://api.polygon.io/page-2?apiKey=must-not-persist",
        })

    provider = PolygonHistoricalProvider(
        api_key="test-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        requests_per_minute=1_000_000,
        sleep=lambda _: None,
    )
    pages = list(provider.iter_pages(HistoricalBarsRequest("nvda", date(2024, 3, 11), date(2024, 3, 11))))
    assert len(pages) == 2
    assert pages[0].duplicate_count == 2
    assert pages[0].next_cursor == "https://api.polygon.io/page-2"
    result = pd.concat([page.bars for page in pages])
    assert result["symbol"].unique().tolist() == ["NVDA"]
    assert result["adjustment_status"].unique().tolist() == ["adjusted"]
    assert result["source"].unique().tolist() == ["polygon"]
    assert result["vwap"].iloc[0] == pytest.approx(100.4)
    assert result["trade_count"].iloc[0] == 42
    assert all("test-key" not in str(page.next_cursor) for page in pages)
    assert len(calls) == 2


def test_polygon_retries_429_with_bounded_backoff() -> None:
    attempts = 0
    sleeps: list[float] = []

    def handler(_: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            return httpx.Response(429, headers={"Retry-After": "0.01"})
        return httpx.Response(200, json={"status": "OK", "results": [_aggregate("2024-03-11T13:30:00Z")]})

    provider = PolygonHistoricalProvider(
        api_key="test-key",
        client=httpx.Client(transport=httpx.MockTransport(handler)),
        requests_per_minute=1_000_000,
        max_retries=3,
        sleep=sleeps.append,
    )
    assert len(list(provider.iter_pages(HistoricalBarsRequest("NVDA", date(2024, 3, 11), date(2024, 3, 11))))) == 1
    assert attempts == 3
    assert sleeps.count(0.01) == 2


def test_polygon_missing_credentials_has_setup_message() -> None:
    provider = PolygonHistoricalProvider(api_key=None)
    provider.api_key = None
    status = provider.configuration_status()
    assert status["configured"] is False
    assert "POLYGON_API_KEY" in str(status["message"])
    with pytest.raises(ProviderConfigurationError, match="POLYGON_API_KEY"):
        list(provider.iter_pages(HistoricalBarsRequest("NVDA", date(2024, 3, 11), date(2024, 3, 11))))
