from __future__ import annotations

from dataclasses import asdict, replace
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Callable

import pandas as pd

from .calendar import USEquityCalendar
from .providers import HistoricalBarsRequest, HistoricalMinuteBarProvider
from .quality import DataQualityReport, MarketDataQualityValidator, QualityIssue, preserve_quality_report
from .schema import validate_bars
from .store import ParquetMarketStore


ProgressCallback = Callable[[dict[str, object]], None]


class HistoricalDataIngestor:
    """Idempotent, page-checkpointed historical download coordinator."""

    def __init__(
        self,
        store: ParquetMarketStore,
        *,
        calendar: USEquityCalendar | None = None,
        quality_validator: MarketDataQualityValidator | None = None,
    ) -> None:
        self.store = store
        self.calendar = calendar or USEquityCalendar()
        self.quality = quality_validator or MarketDataQualityValidator(self.calendar)

    def ingest(
        self,
        provider: HistoricalMinuteBarProvider,
        request: HistoricalBarsRequest,
        *,
        resume: bool = True,
        refresh: bool = False,
        progress: ProgressCallback | None = None,
    ) -> dict[str, object]:
        key = _request_key(provider.metadata.name, request)
        checkpoint_path = self._checkpoint_path(key)
        checkpoint = self._read_checkpoint(checkpoint_path)
        if checkpoint.get("status") == "complete" and resume and not refresh:
            return {"status": "already_complete", "checkpoint": str(checkpoint_path), **checkpoint}
        cursor = None if refresh or not resume else _string_or_none(checkpoint.get("next_cursor"))
        pages = int(checkpoint.get("pages_completed", 0)) if cursor else 0
        received = int(checkpoint.get("rows_received", 0)) if cursor else 0
        inserted = int(checkpoint.get("rows_inserted", 0)) if cursor else 0
        provider_duplicates = int(checkpoint.get("provider_duplicates", 0)) if cursor else 0
        excluded_outside = int(checkpoint.get("excluded_outside_regular_session", 0)) if cursor else 0
        provider_out_of_order = int(checkpoint.get("provider_out_of_order", 0)) if cursor else 0
        state = self._state(provider, request, status="running", next_cursor=cursor)
        state.update({"pages_completed": pages, "rows_received": received, "rows_inserted": inserted})
        self._write_checkpoint(checkpoint_path, state)
        self._update_catalog(key, state, include_coverage=False)
        try:
            for page in provider.iter_pages(request, cursor=cursor):
                incoming = page.bars
                received += page.raw_result_count
                provider_duplicates += page.duplicate_count
                provider_out_of_order += page.out_of_order_count
                if request.regular_session_only and not incoming.empty:
                    regular = self.calendar.regular_session_mask(incoming["timestamp"])
                    excluded_outside += int((~regular).sum())
                    incoming = incoming.loc[regular].reset_index(drop=True)
                if not incoming.empty:
                    canonical, _ = validate_bars(incoming, regular_session_only=request.regular_session_only)
                    inserted += self.store.upsert_bars(canonical)
                pages += 1
                cursor = page.next_cursor
                state = self._state(provider, request, status="running", next_cursor=cursor)
                state.update({
                    "pages_completed": pages,
                    "rows_received": received,
                    "rows_inserted": inserted,
                    "provider_duplicates": provider_duplicates,
                    "excluded_outside_regular_session": excluded_outside,
                    "provider_out_of_order": provider_out_of_order,
                    "last_provider_request_id": page.provider_request_id,
                })
                self._write_checkpoint(checkpoint_path, state)
                self._update_catalog(key, state, include_coverage=False)
                if progress:
                    progress({"event": "page", "symbol": request.symbol, **state})
        except Exception as exc:
            state.update({"status": "interrupted", "last_error": str(exc), "updated_at": datetime.now(UTC).isoformat()})
            self._write_checkpoint(checkpoint_path, state)
            self._update_catalog(key, state, include_coverage=False)
            raise

        stored = self.store.read_bars(
            symbols=[request.symbol],
            start=pd.Timestamp(request.start_date, tz="America/New_York"),
            end=pd.Timestamp(request.end_date, tz="America/New_York") + pd.Timedelta(days=1),
        )
        report = self.quality.inspect(
            stored,
            symbol=request.symbol,
            start_date=request.start_date.isoformat(),
            end_date=request.end_date.isoformat(),
        )
        additions: list[QualityIssue] = []
        if provider_duplicates:
            additions.append(QualityIssue(
                "duplicate_provider_response",
                "warning",
                "Identical provider duplicates were deterministically collapsed by symbol/timestamp.",
                provider_duplicates,
            ))
        if excluded_outside:
            additions.append(QualityIssue(
                "excluded_extended_hours",
                "warning",
                "Bars outside official XNYS regular sessions were excluded from regular-session storage.",
                excluded_outside,
            ))
        if provider_out_of_order:
            additions.append(QualityIssue(
                "out_of_order_provider_response",
                "warning",
                "Out-of-order provider bars were recorded and deterministically sorted during canonical conversion.",
                provider_out_of_order,
            ))
        if additions:
            report = replace(report, status="limited" if report.status == "usable" else report.status, issues=(*report.issues, *additions))
        report_path = preserve_quality_report(self.store.root, report)
        state = self._state(provider, request, status="complete", next_cursor=None)
        state.update({
            "pages_completed": pages,
            "rows_received": received,
            "rows_inserted": inserted,
            "provider_duplicates": provider_duplicates,
            "excluded_outside_regular_session": excluded_outside,
            "provider_out_of_order": provider_out_of_order,
            "quality_status": report.status,
            "quality_report": str(report_path),
        })
        self._write_checkpoint(checkpoint_path, state)
        self._update_catalog(key, state, include_coverage=True)
        if progress:
            progress({"event": "complete", "symbol": request.symbol, **state})
        return {"checkpoint": str(checkpoint_path), **state}

    def validate_stored(
        self,
        *,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> DataQualityReport:
        bars = self.store.read_bars(
            symbols=[symbol] if symbol else None,
            start=pd.Timestamp(start_date, tz="America/New_York") if start_date else None,
            end=(pd.Timestamp(end_date, tz="America/New_York") + pd.Timedelta(days=1)) if end_date else None,
        )
        report = self.quality.inspect(bars, symbol=symbol, start_date=start_date, end_date=end_date)
        preserve_quality_report(self.store.root, report)
        return report

    def _checkpoint_path(self, key: str) -> Path:
        return self.store.root / "ingestion" / "checkpoints" / f"{key}.json"

    @staticmethod
    def _read_checkpoint(path: Path) -> dict[str, object]:
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    @staticmethod
    def _write_checkpoint(path: Path, state: dict[str, object]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(state, indent=2, sort_keys=True), encoding="utf-8")
        temporary.replace(path)

    @staticmethod
    def _state(
        provider: HistoricalMinuteBarProvider,
        request: HistoricalBarsRequest,
        *,
        status: str,
        next_cursor: str | None,
    ) -> dict[str, object]:
        return {
            "provider": provider.metadata.name,
            "symbol": request.symbol,
            "start_date": request.start_date.isoformat(),
            "end_date": request.end_date.isoformat(),
            "timeframe": request.timeframe,
            "adjustment_status": "adjusted" if request.adjusted else "unadjusted" if request.adjusted is False else "unknown",
            "regular_session_only": request.regular_session_only,
            "status": status,
            "next_cursor": next_cursor,
            "updated_at": datetime.now(UTC).isoformat(),
        }

    def _update_catalog(self, key: str, state: dict[str, object], *, include_coverage: bool) -> None:
        catalog = self.store.read_catalog()
        ingestions = dict(catalog.get("ingestions") or {})
        ingestions[key] = state
        catalog.update({"version": 1, "ingestions": ingestions})
        if include_coverage:
            catalog["coverage"] = self.store.coverage()
        self.store.write_catalog(catalog)


def _request_key(provider: str, request: HistoricalBarsRequest) -> str:
    payload = {
        "provider": provider,
        **asdict(request),
        "start_date": request.start_date.isoformat(),
        "end_date": request.end_date.isoformat(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:12]
    adjustment = "adjusted" if request.adjusted else "unadjusted" if request.adjusted is False else "unknown"
    return f"{provider}_{request.symbol}_{request.start_date}_{request.end_date}_{adjustment}_{digest}"


def _string_or_none(value: object) -> str | None:
    return str(value) if value else None
