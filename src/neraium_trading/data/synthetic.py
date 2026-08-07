from __future__ import annotations

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from ..config import TradingConfig
from .calendar import USEquityCalendar
from .schema import validate_bars


SYNTHETIC_DATASET_ID = "neraium-deterministic-synthetic-minute-v1"


def generate_synthetic_bars(
    config: TradingConfig,
    *,
    start: str = "2024-01-02",
    sessions: int = 42,
    seed: int = 73421,
) -> pd.DataFrame:
    """Create correlated but non-real demo bars.

    The output is intentionally deterministic and must never be represented as
    actual market history.
    """

    rng = np.random.default_rng(seed)
    session_dates = _trading_dates(start, sessions)
    symbols = config.all_symbols
    start_prices = {
        "SPY": 475.0,
        "QQQ": 405.0,
        "SMH": 170.0,
        "XLK": 190.0,
        "NVDA": 49.0,
        "AAPL": 185.0,
        "MSFT": 375.0,
    }
    betas = {
        "SPY": (1.0, 0.0, 0.0),
        "QQQ": (1.05, 0.55, 0.0),
        "SMH": (1.0, 0.65, 0.7),
        "XLK": (0.95, 0.7, 0.2),
        "NVDA": (1.15, 0.8, 1.0),
        "AAPL": (0.9, 0.8, 0.15),
        "MSFT": (0.95, 0.85, 0.2),
    }
    price = {symbol: start_prices.get(symbol, 100.0) for symbol in symbols}
    rows: list[dict[str, object]] = []
    eastern = ZoneInfo(config.market_timezone)
    calendar = USEquityCalendar()
    for day_index, session_date in enumerate(session_dates):
        session_minutes = calendar.expected_minutes(session_date)
        minute_count = len(session_minutes)
        regime = 0.000025 * np.sin(day_index / 4.0) + rng.normal(0.0, 0.000018)
        gap_market = rng.normal(0.0, 0.0035)
        day_market = rng.normal(0.0, 0.00045, minute_count) + regime
        day_growth = rng.normal(0.0, 0.00028, minute_count)
        day_sector = rng.normal(0.0, 0.00032, minute_count)
        # Recurring intraday motifs give the memory engine real structure to retrieve.
        motif = day_index % 6
        if motif in {1, 4}:
            day_growth[45:90] += np.linspace(-0.00015, 0.00035, 45)
            day_sector[55:110] += 0.00016
        if motif == 3:
            day_market[20:50] -= 0.00022
            day_market[50:85] += 0.00024
        for symbol_index, symbol in enumerate(symbols):
            market_beta, growth_beta, sector_beta = betas.get(symbol, (1.0, 0.5, 0.3))
            gap = gap_market * market_beta + rng.normal(0.0, 0.002 + symbol_index * 0.0001)
            previous_close = price[symbol]
            last_close = previous_close * (1.0 + gap)
            base_volume = {
                "SPY": 180_000,
                "QQQ": 130_000,
                "SMH": 22_000,
                "XLK": 18_000,
                "NVDA": 95_000,
                "AAPL": 65_000,
                "MSFT": 35_000,
            }.get(symbol, 25_000)
            for minute in range(minute_count):
                idiosyncratic = rng.normal(0.0, 0.00034 + symbol_index * 0.000025)
                minute_return = (
                    day_market[minute] * market_beta
                    + day_growth[minute] * growth_beta
                    + day_sector[minute] * sector_beta
                    + idiosyncratic
                )
                if symbol == "NVDA" and motif in {1, 4} and 48 <= minute < 100:
                    minute_return += 0.00019
                open_price = last_close
                close_price = max(0.01, open_price * (1.0 + minute_return))
                wick = abs(rng.normal(0.00018, 0.00008))
                high = max(open_price, close_price) * (1.0 + wick)
                low = min(open_price, close_price) * (1.0 - wick)
                u_shape = 1.0 + 2.3 * abs(minute - 195) / 195
                motif_volume = 1.7 if motif in {1, 4} and 45 <= minute < 105 else 1.0
                volume = int(max(100, base_volume * u_shape * motif_volume * rng.lognormal(0.0, 0.22)))
                local_timestamp = session_minutes[minute].to_pydatetime()
                rows.append(
                    {
                        "symbol": symbol,
                        "timestamp": local_timestamp.astimezone(ZoneInfo("UTC")),
                        "open": round(open_price, 6),
                        "high": round(high, 6),
                        "low": round(low, 6),
                        "close": round(close_price, 6),
                        "volume": volume,
                        "source": "synthetic",
                        "adjustment_status": "unknown",
                        "data_kind": "synthetic",
                    }
                )
                last_close = close_price
            price[symbol] = last_close
    frame, _ = validate_bars(pd.DataFrame(rows))
    return frame


def _trading_dates(start: str, sessions: int) -> list[date]:
    calendar = USEquityCalendar()
    cursor = date.fromisoformat(start)
    horizon = cursor + timedelta(days=max(30, sessions * 3))
    available = calendar.sessions(cursor, horizon)
    while len(available) < sessions:
        horizon += timedelta(days=sessions * 2)
        available = calendar.sessions(cursor, horizon)
    return [date.fromisoformat(value) for value in available[:sessions]]
