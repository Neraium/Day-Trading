from datetime import datetime
from zoneinfo import ZoneInfo

import pandas as pd
import pytest

from neraium_trading.data.providers import HistoricalFileProvider, MarketDataProvider
from neraium_trading.data.schema import MarketDataValidationError, validate_bars
from neraium_trading.config import TradingConfig


def bars() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "symbol": "nvda",
                "timestamp": "2024-03-01 09:30:00",
                "open": 100,
                "high": 101,
                "low": 99,
                "close": 100.5,
                "volume": 1000,
            },
            {
                "symbol": "nvda",
                "timestamp": "2024-03-01 09:31:00",
                "open": 100.5,
                "high": 101.5,
                "low": 100,
                "close": 101,
                "volume": 1200,
            },
        ]
    )


def test_validation_canonicalizes_symbols_and_us_market_timestamps() -> None:
    result, summary = validate_bars(bars())
    assert result["symbol"].tolist() == ["NVDA", "NVDA"]
    assert str(result["timestamp"].dt.tz) == "UTC"
    assert result.iloc[0]["timestamp"] == pd.Timestamp("2024-03-01T14:30:00Z")
    assert summary.row_count == 2


@pytest.mark.parametrize(
    "mutation, message",
    [
        (lambda frame: frame.assign(high=98), "high must"),
        (lambda frame: pd.concat([frame, frame.iloc[[0]]]), "duplicate"),
        (lambda frame: frame.assign(volume=-1), "non-negative"),
        (lambda frame: frame.assign(timestamp="2024-03-01 08:00:00"), "outside"),
    ],
)
def test_validation_rejects_invalid_market_bars(mutation, message: str) -> None:
    with pytest.raises(MarketDataValidationError, match=message):
        validate_bars(mutation(bars()))


def test_historical_csv_provider_implements_provider_boundary(tmp_path) -> None:
    path = tmp_path / "NVDA_sample.csv"
    bars().drop(columns="symbol").to_csv(path, index=False)
    provider: MarketDataProvider = HistoricalFileProvider([path])
    result = provider.load_bars()
    assert result["symbol"].unique().tolist() == ["NVDA"]


def test_configurable_historical_universe_has_liquid_equities_and_context() -> None:
    required = {"SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMD", "AMZN", "META", "GOOGL", "TSLA"}
    assert required <= set(TradingConfig().historical_universe)
