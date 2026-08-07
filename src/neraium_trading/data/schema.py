from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import StrEnum
from zoneinfo import ZoneInfo

import pandas as pd

from .calendar import USEquityCalendar


REQUIRED_COLUMNS = ["symbol", "timestamp", "open", "high", "low", "close", "volume"]
OPTIONAL_COLUMNS = [
    "vwap",
    "trade_count",
    "source",
    "adjustment_status",
    "ingestion_timestamp",
    "data_kind",
]
CANONICAL_COLUMNS = [*REQUIRED_COLUMNS, *OPTIONAL_COLUMNS]
NUMERIC_COLUMNS = ["open", "high", "low", "close", "volume"]


class AdjustmentStatus(StrEnum):
    ADJUSTED = "adjusted"
    UNADJUSTED = "unadjusted"
    UNKNOWN = "unknown"


class DataKind(StrEnum):
    REAL = "real"
    SYNTHETIC = "synthetic"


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
    adjustment_statuses: tuple[str, ...]
    data_kinds: tuple[str, ...]


def validate_bars(
    frame: pd.DataFrame,
    *,
    assumed_timezone: str = "America/New_York",
    regular_session_only: bool = True,
    calendar: USEquityCalendar | None = None,
    default_source: str = "unknown",
    default_adjustment_status: str | AdjustmentStatus = AdjustmentStatus.UNKNOWN,
    default_data_kind: str | DataKind = DataKind.REAL,
    ingestion_timestamp: datetime | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, ValidationSummary]:
    """Validate and deterministically convert bars to Neraium's UTC schema."""

    issues: list[str] = []
    missing = sorted(set(REQUIRED_COLUMNS) - set(frame.columns))
    if missing:
        raise MarketDataValidationError([f"missing required columns: {', '.join(missing)}"])
    result = frame.loc[:, [column for column in CANONICAL_COLUMNS if column in frame.columns]].copy()
    result["symbol"] = result["symbol"].astype("string").str.strip().str.upper()
    if result["symbol"].isna().any() or (result["symbol"] == "").any():
        issues.append("symbol contains empty values")
    try:
        result["timestamp"] = result["timestamp"].map(
            lambda value: _canonical_timestamp(value, assumed_timezone)
        )
        result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
    except (ValueError, TypeError, pd.errors.OutOfBoundsDatetime) as exc:
        issues.append(f"timestamp parsing failed or is timezone ambiguous: {exc}")
    for column in NUMERIC_COLUMNS:
        result[column] = pd.to_numeric(result[column], errors="coerce")
        if result[column].isna().any():
            issues.append(f"{column} contains missing or non-numeric values")
    if "timestamp" in result and result["timestamp"].isna().any():
        issues.append("timestamp contains missing or unparseable values")
    if "vwap" in result:
        supplied = result["vwap"].notna()
        result["vwap"] = pd.to_numeric(result["vwap"], errors="coerce").astype("Float64")
        if (supplied & result["vwap"].isna()).any():
            issues.append("VWAP contains non-numeric values")
    else:
        result["vwap"] = pd.Series(pd.NA, index=result.index, dtype="Float64")
    if "trade_count" in result:
        supplied = result["trade_count"].notna()
        result["trade_count"] = pd.to_numeric(result["trade_count"], errors="coerce").astype("Int64")
        if (supplied & result["trade_count"].isna()).any():
            issues.append("trade count contains non-numeric values")
    else:
        result["trade_count"] = pd.Series(pd.NA, index=result.index, dtype="Int64")
    result["source"] = result.get("source", pd.Series(default_source, index=result.index)).fillna(default_source).astype("string")
    result["adjustment_status"] = result.get(
        "adjustment_status", pd.Series(str(default_adjustment_status), index=result.index)
    ).fillna(str(default_adjustment_status)).astype("string").str.lower()
    result["data_kind"] = result.get(
        "data_kind", pd.Series(str(default_data_kind), index=result.index)
    ).fillna(str(default_data_kind)).astype("string").str.lower()
    captured_at = pd.Timestamp(ingestion_timestamp or datetime.now(UTC))
    if "ingestion_timestamp" in result:
        result["ingestion_timestamp"] = pd.to_datetime(result["ingestion_timestamp"], utc=True, errors="coerce").fillna(captured_at)
    else:
        result["ingestion_timestamp"] = captured_at
    if issues:
        raise MarketDataValidationError(issues)
    allowed_adjustments = {value.value for value in AdjustmentStatus}
    bad_adjustments = sorted(set(result["adjustment_status"].dropna()) - allowed_adjustments)
    if bad_adjustments:
        issues.append(f"invalid adjustment status: {', '.join(bad_adjustments)}")
    allowed_kinds = {value.value for value in DataKind}
    bad_kinds = sorted(set(result["data_kind"].dropna()) - allowed_kinds)
    if bad_kinds:
        issues.append(f"invalid data kind: {', '.join(bad_kinds)}")
    if (result[["open", "high", "low", "close"]] <= 0).any().any():
        issues.append("OHLC prices must be positive")
    if (result["volume"] < 0).any():
        issues.append("volume must be non-negative")
    if result["vwap"].dropna().le(0).any():
        issues.append("VWAP must be positive when present")
    if result["trade_count"].dropna().lt(0).any():
        issues.append("trade count must be non-negative")
    if (result["high"] < result[["open", "low", "close"]].max(axis=1)).any():
        issues.append("high must be greater than or equal to open, low, and close")
    if (result["low"] > result[["open", "high", "close"]].min(axis=1)).any():
        issues.append("low must be less than or equal to open, high, and close")
    if result.duplicated(["symbol", "timestamp"]).any():
        issues.append("duplicate symbol/timestamp bars are not allowed")
    if regular_session_only and not result.empty:
        mask = (calendar or USEquityCalendar()).regular_session_mask(result["timestamp"])
        if (~mask).any():
            issues.append(f"{int((~mask).sum())} rows fall outside the official XNYS regular session")
    if issues:
        raise MarketDataValidationError(issues)
    result = result.loc[:, CANONICAL_COLUMNS]
    result = result.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
    summary = ValidationSummary(
        row_count=len(result),
        symbol_count=int(result["symbol"].nunique()),
        first_timestamp=result["timestamp"].min(),
        last_timestamp=result["timestamp"].max(),
        assumed_timezone=assumed_timezone,
        adjustment_statuses=tuple(sorted(result["adjustment_status"].unique())),
        data_kinds=tuple(sorted(result["data_kind"].unique())),
    )
    return result, summary


def _canonical_timestamp(value: object, assumed_timezone: str) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    if timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(ZoneInfo(assumed_timezone), ambiguous="raise", nonexistent="raise")
    return timestamp.tz_convert("UTC")
