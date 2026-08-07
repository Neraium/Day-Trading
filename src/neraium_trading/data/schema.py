from __future__ import annotations

from dataclasses import dataclass
from datetime import time
from zoneinfo import ZoneInfo

import pandas as pd


CANONICAL_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]


class MarketDataValidationError(ValueError):
    def __init__(self, issues: list[str]) -> None:
        self.issues = issues
        super().__init__("; ".join(issues))


@dataclass(frozen=True)
class ValidationSummary:
    row_count: int
    symbol_count: int
    first_timestamp: pd.Timestamp
    last_timestamp: pd.Timestamp
    assumed_timezone: str


def validate_bars(
    frame: pd.DataFrame,
    *,
    assumed_timezone: str = "America/New_York",
    regular_session_only: bool = True,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate and canonicalize minute OHLCV bars.

    Naive input timestamps are explicitly interpreted in ``assumed_timezone``;
    canonical timestamps are timezone-aware UTC instants.
    """

    issues: list[str] = []
    missing = sorted(set(CANONICAL_COLUMNS) - set(frame.columns))
    if missing:
        raise MarketDataValidationError([f"missing required columns: {', '.join(missing)}"])
    result = frame.loc[:, CANONICAL_COLUMNS].copy()
    result["symbol"] = result["symbol"].astype("string").str.strip().str.upper()
    if result["symbol"].isna().any() or (result["symbol"] == "").any():
        issues.append("symbol contains empty values")
    try:
        result["timestamp"] = result["timestamp"].map(
            lambda value: _canonical_timestamp(value, assumed_timezone)
        )
        result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
    except (ValueError, TypeError, pd.errors.OutOfBoundsDatetime) as exc:
        issues.append(f"timestamp parsing failed: {exc}")
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            issues.append(f"{column} contains missing or non-numeric values")
    if issues:
        raise MarketDataValidationError(issues)
    if (result[["open", "high", "low", "close"]] <= 0).any().any():
        issues.append("OHLC prices must be positive")
    if (result["volume"] < 0).any():
        issues.append("volume must be non-negative")
    if (result["high"] < result[["open", "low", "close"]].max(axis=1)).any():
        issues.append("high must be greater than or equal to open, low, and close")
    if (result["low"] > result[["open", "high", "close"]].min(axis=1)).any():
        issues.append("low must be less than or equal to open, high, and close")
    if result.duplicated(["symbol", "timestamp"]).any():
        issues.append("duplicate symbol/timestamp bars are not allowed")
    if regular_session_only:
        local = result["timestamp"].dt.tz_convert(ZoneInfo("America/New_York"))
        clock = local.dt.time
        out_of_session = (clock < time(9, 30)) | (clock >= time(16, 0)) | (local.dt.weekday >= 5)
        if out_of_session.any():
            issues.append(f"{int(out_of_session.sum())} rows fall outside the US regular session")
    if issues:
        raise MarketDataValidationError(issues)
    result = result.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
    summary = ValidationSummary(
        row_count=len(result),
        symbol_count=int(result["symbol"].nunique()),
        first_timestamp=result["timestamp"].min(),
        last_timestamp=result["timestamp"].max(),
        assumed_timezone=assumed_timezone,
    )
    return result, summary


def _canonical_timestamp(value: object, assumed_timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(ZoneInfo(assumed_timezone), ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert("UTC")

