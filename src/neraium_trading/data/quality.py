from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
import json
import uuid

import pandas as pd

from .calendar import USEquityCalendar


@dataclass(frozen=True)
class QualityIssue:
    code: str
    severity: str
    message: str
    count: int
    examples: tuple[str, ...] = ()


@dataclass(frozen=True)
class DataQualityReport:
    status: str
    symbol: str | None
    start_date: str | None
    end_date: str | None
    row_count: int
    expected_minute_count: int
    observed_minute_count: int
    completeness: float | None
    issues: tuple[QualityIssue, ...] = field(default_factory=tuple)
    generated_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class MarketDataQualityValidator:
    def __init__(self, calendar: USEquityCalendar | None = None, *, discontinuity_threshold: float = 0.30) -> None:
        self.calendar = calendar or USEquityCalendar()
        self.discontinuity_threshold = discontinuity_threshold

    def inspect(
        self,
        frame: pd.DataFrame,
        *,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> DataQualityReport:
        issues: list[QualityIssue] = []
        rows = frame.copy()
        if symbol is not None and "symbol" in rows:
            rows = rows[rows["symbol"].astype(str).str.upper() == symbol.upper()]
        timestamps = pd.to_datetime(rows.get("timestamp", pd.Series(dtype=object)), utc=True, errors="coerce")
        naive_count = 0
        if "timestamp" in rows:
            naive_count = sum(_is_naive(value) for value in rows["timestamp"])
        if naive_count:
            issues.append(QualityIssue("timezone_ambiguity", "error", "Naive timestamps require an explicit assumed timezone.", naive_count))
        invalid_ts = int(timestamps.isna().sum())
        if invalid_ts:
            issues.append(QualityIssue("invalid_timestamp", "error", "Timestamps could not be interpreted as UTC instants.", invalid_ts))
        duplicates = int(pd.DataFrame({"symbol": rows.get("symbol"), "timestamp": timestamps}).duplicated().sum()) if len(rows) else 0
        if duplicates:
            issues.append(QualityIssue("duplicate_timestamp", "error", "Duplicate symbol/timestamp bars were found.", duplicates))
        out_of_order = 0
        if len(rows) and timestamps.notna().all():
            probe = pd.DataFrame({"symbol": rows["symbol"].astype(str), "timestamp": timestamps})
            out_of_order = sum(not group["timestamp"].is_monotonic_increasing for _, group in probe.groupby("symbol", sort=False))
        if out_of_order:
            issues.append(QualityIssue("out_of_order", "warning", "One or more symbol streams are out of timestamp order.", out_of_order))
        required_prices = {"open", "high", "low", "close"}
        if required_prices.issubset(rows.columns):
            price = rows[list(required_prices)].apply(pd.to_numeric, errors="coerce")
            invalid_price = int(price.isna().any(axis=1).sum())
            if invalid_price:
                issues.append(QualityIssue("invalid_price", "error", "Missing or non-numeric prices were found.", invalid_price))
            negative = int((price <= 0).any(axis=1).sum())
            if negative:
                issues.append(QualityIssue("negative_price", "error", "Non-positive prices were found.", negative))
            invalid_ohlc = int(((price["high"] < price[["open", "low", "close"]].max(axis=1)) | (price["low"] > price[["open", "high", "close"]].min(axis=1))).sum())
            if invalid_ohlc:
                issues.append(QualityIssue("invalid_ohlc", "error", "OHLC relationships are inconsistent.", invalid_ohlc))
        if "volume" in rows:
            volume = pd.to_numeric(rows["volume"], errors="coerce")
            invalid_volume = int(volume.isna().sum())
            if invalid_volume:
                issues.append(QualityIssue("invalid_volume", "error", "Missing or non-numeric volume was found.", invalid_volume))
            negative_volume = int((volume < 0).sum())
            if negative_volume:
                issues.append(QualityIssue("negative_volume", "error", "Negative volume was found.", negative_volume))
        if len(rows) and timestamps.notna().all():
            outside = ~self.calendar.regular_session_mask(pd.Series(timestamps, index=rows.index))
            if outside.any():
                examples = tuple(timestamp.isoformat() for timestamp in timestamps[outside].head(5))
                issues.append(QualityIssue("outside_regular_session", "error", "Bars outside requested XNYS regular sessions were found.", int(outside.sum()), examples))
        statuses = sorted(set(rows.get("adjustment_status", pd.Series(dtype=str)).dropna().astype(str)))
        if len(statuses) > 1:
            issues.append(QualityIssue("mixed_adjustment_status", "error", f"Adjustment statuses are mixed: {', '.join(statuses)}.", len(statuses)))
        if "close" in rows and len(rows):
            ordered = rows.assign(_timestamp=timestamps).sort_values(["symbol", "_timestamp"])
            jumps = ordered.groupby("symbol", sort=False)["close"].pct_change(fill_method=None).abs()
            suspicious = jumps > self.discontinuity_threshold
            if suspicious.any():
                examples = tuple(ordered.loc[suspicious, "_timestamp"].head(5).map(lambda value: value.isoformat()))
                issues.append(QualityIssue("suspicious_discontinuity", "warning", "Large price discontinuities may indicate a split or adjustment mismatch.", int(suspicious.sum()), examples))

        observed = pd.DatetimeIndex(timestamps.dropna().unique()).sort_values()
        inferred_start = start_date or (_local_date(observed.min()) if len(observed) else None)
        inferred_end = end_date or (_local_date(observed.max()) if len(observed) else None)
        expected = pd.DatetimeIndex([], tz="UTC")
        expected_total = 0
        observed_total = 0
        missing_sessions: list[str] = []
        if inferred_start and inferred_end:
            session_labels = self.calendar.sessions(inferred_start, inferred_end)
            expected_parts = [self.calendar.expected_minutes(session) for session in session_labels]
            expected = expected_parts[0].append(expected_parts[1:]) if expected_parts else expected
            symbols = sorted(rows["symbol"].dropna().astype(str).unique()) if "symbol" in rows else [symbol or "unknown"]
            if not symbols and symbol:
                symbols = [symbol.upper()]
            expected_total = len(expected) * len(symbols)
            missing_minutes: list[str] = []
            for current_symbol in symbols:
                symbol_timestamps = pd.DatetimeIndex(
                    pd.to_datetime(rows.loc[rows["symbol"].astype(str) == current_symbol, "timestamp"], utc=True).unique()
                ).sort_values() if "symbol" in rows else observed
                observed_total += len(symbol_timestamps.intersection(expected))
                observed_set = set(symbol_timestamps)
                for session in session_labels:
                    if not any(value in observed_set for value in self.calendar.expected_minutes(session)):
                        missing_sessions.append(f"{current_symbol}:{session}")
                missing = expected.difference(symbol_timestamps)
                missing_minutes.extend(f"{current_symbol}:{value.isoformat()}" for value in missing[:5])
            if missing_sessions:
                issues.append(QualityIssue("missing_sessions", "warning", "Expected XNYS sessions contain no bars.", len(missing_sessions), tuple(missing_sessions[:5])))
            missing_count = max(0, expected_total - observed_total)
            if missing_count:
                issues.append(QualityIssue("missing_intervals", "warning", "Expected regular-session minutes contain no bar.", missing_count, tuple(missing_minutes[:5])))
        completeness = min(1.0, observed_total / expected_total) if expected_total else None
        status = "rejected" if any(issue.severity == "error" for issue in issues) else "limited" if issues else "usable"
        return DataQualityReport(
            status=status,
            symbol=symbol.upper() if symbol else None,
            start_date=inferred_start,
            end_date=inferred_end,
            row_count=len(rows),
            expected_minute_count=expected_total,
            observed_minute_count=observed_total if expected_total else len(observed),
            completeness=round(completeness, 6) if completeness is not None else None,
            issues=tuple(issues),
        )


def preserve_quality_report(root: str | Path, report: DataQualityReport) -> Path:
    directory = Path(root) / "quality" / "reports" / (report.symbol or "multiple")
    directory.mkdir(parents=True, exist_ok=True)
    identifier = uuid.uuid4().hex[:12]
    path = directory / f"{report.start_date or 'unknown'}_{report.end_date or 'unknown'}_{identifier}.json"
    path.write_text(json.dumps(report.to_dict(), indent=2, sort_keys=True), encoding="utf-8")
    return path


def _is_naive(value: object) -> bool:
    try:
        return pd.Timestamp(value).tzinfo is None
    except Exception:
        return False


def _local_date(value: pd.Timestamp) -> str:
    return value.tz_convert("America/New_York").date().isoformat()
