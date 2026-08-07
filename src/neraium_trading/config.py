from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _symbols_from_environment(name: str, defaults: tuple[str, ...]) -> tuple[str, ...]:
    raw = os.getenv(name)
    if not raw:
        return defaults
    return tuple(dict.fromkeys(value.strip().upper() for value in raw.split(",") if value.strip()))


@dataclass(frozen=True)
class TradingConfig:
    data_dir: Path = field(
        default_factory=lambda: Path(os.getenv("NERAIUM_TRADING_DATA_DIR", PROJECT_ROOT / "data"))
    )
    watchlist: tuple[str, ...] = field(
        default_factory=lambda: _symbols_from_environment(
            "NERAIUM_TRADING_WATCHLIST",
            ("NVDA", "AAPL", "MSFT"),
        )
    )
    historical_universe: tuple[str, ...] = field(
        default_factory=lambda: _symbols_from_environment(
            "NERAIUM_TRADING_UNIVERSE",
            (
                "SPY", "QQQ", "IWM", "DIA", "AAPL", "MSFT", "NVDA", "AMD",
                "AMZN", "META", "GOOGL", "TSLA", "SMH", "XLK", "XLY", "XLC",
            ),
        )
    )
    broad_market_symbol: str = "SPY"
    growth_market_symbol: str = "QQQ"
    context_symbols: tuple[str, ...] = ("SPY", "QQQ", "SMH", "XLK")
    sector_by_symbol: dict[str, str] = field(
        default_factory=lambda: {
            "NVDA": "SMH",
            "AAPL": "XLK",
            "MSFT": "XLK",
            "AMD": "SMH",
            "AMZN": "XLY",
            "META": "XLC",
            "GOOGL": "XLC",
            "TSLA": "XLY",
        }
    )
    market_timezone: str = "America/New_York"
    session_open: str = "09:30"
    session_close: str = "16:00"
    opening_range_minutes: int = 15
    outcome_windows: tuple[int, ...] = (5, 15, 30, 60)
    memory_sample_minutes: int = 5
    match_limit: int = 18

    @property
    def all_symbols(self) -> tuple[str, ...]:
        active_sectors = tuple(
            self.sector_by_symbol[symbol]
            for symbol in self.watchlist
            if symbol in self.sector_by_symbol
        )
        return tuple(
            dict.fromkeys(
                (
                    *self.watchlist,
                    self.broad_market_symbol,
                    self.growth_market_symbol,
                    *self.context_symbols,
                    *active_sectors,
                )
            )
        )
