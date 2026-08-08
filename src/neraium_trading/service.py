from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

from .batch_evaluation import BatchRetrievalEvaluator
from .config import TradingConfig
from .data.calendar import USEquityCalendar
from .data.ingestion import HistoricalDataIngestor
from .data.providers import (
    HistoricalBarsRequest,
    HistoricalFileProvider,
    HistoricalMinuteBarProvider,
    PolygonHistoricalProvider,
    configured_provider_statuses,
)
from .data.quality import MarketDataQualityValidator, QualityIssue, preserve_quality_report
from .data.store import ParquetMarketStore
from .data.synthetic import SYNTHETIC_DATASET_ID, generate_synthetic_bars
from .evaluation import RetrievalEvaluator
from .features import FEATURE_VERSION, IntradayFeatureEngine
from .memory import ParquetBehavioralMemoryRepository, MarketBehavioralMemory
from .replay import HistoricalReplayEngine


class NeraiumTradingService:
    def __init__(self, config: TradingConfig | None = None) -> None:
        self.config = config or TradingConfig()
        self.calendar = USEquityCalendar()
        self.store = ParquetMarketStore(self.config.data_dir)
        self.ingestor = HistoricalDataIngestor(self.store, calendar=self.calendar)
        self.memory_repository = ParquetBehavioralMemoryRepository(
            self.config.data_dir / "memory" / "states.parquet"
        )
        self._replay: HistoricalReplayEngine | None = None

    def bootstrap_demo(self, *, force: bool = False, sessions: int = 42) -> dict[str, object]:
        memory_path = self.config.data_dir / "memory" / "states.parquet"
        if self.store.exists() and memory_path.exists() and not force:
            metadata = self.store.read_metadata()
            return {"status": "existing", **metadata}
        if force:
            self.store.clear_processed_dataset()
        elif self.store.bars_exist():
            raise ValueError(
                "Stored market bars already exist. Synthetic data cannot be mixed with real history; use a separate --data-dir or explicitly bootstrap --force."
            )
        bars = generate_synthetic_bars(self.config, sessions=sessions)
        return self._process_full(
            bars,
            dataset_id=SYNTHETIC_DATASET_ID,
            source="deterministic synthetic demonstration data",
            is_synthetic=True,
        )

    def import_files(
        self,
        paths: Sequence[str | Path],
        *,
        assumed_timezone: str = "America/New_York",
        adjustment_status: str = "unknown",
    ) -> dict[str, object]:
        file_provider = HistoricalFileProvider(
            paths,
            assumed_timezone=assumed_timezone,
            adjustment_status=adjustment_status,
        )
        bars = file_provider.load_bars()
        report = MarketDataQualityValidator(self.calendar).inspect(bars)
        if file_provider.out_of_order_count:
            report = replace(
                report,
                status="limited" if report.status == "usable" else report.status,
                issues=(*report.issues, QualityIssue(
                    "out_of_order_import",
                    "warning",
                    "Out-of-order imported bars were recorded and deterministically sorted during canonical conversion.",
                    file_provider.out_of_order_count,
                )),
            )
        if report.status == "rejected":
            raise ValueError("Imported data failed quality validation: " + "; ".join(issue.message for issue in report.issues if issue.severity == "error"))
        report_path = preserve_quality_report(self.config.data_dir, report)
        inserted = self.store.upsert_bars(bars)
        first_date = bars["timestamp"].dt.tz_convert(self.config.market_timezone).dt.date.min().isoformat()
        feature_result = self.rebuild_features(start_date=first_date)
        metadata = self._refresh_metadata(
            dataset_id="real-market-history-v1",
            source="user-supplied historical files",
            is_synthetic=False,
            historical_data_quality=report.status,
        )
        return {
            "status": "created",
            "rows_received": len(bars),
            "rows_inserted": inserted,
            "quality_status": report.status,
            "quality_report": str(report_path),
            "features": feature_result,
            **metadata,
        }

    def providers(self) -> list[dict[str, object]]:
        return configured_provider_statuses()

    def download(
        self,
        symbol: str,
        start_date: str | date,
        end_date: str | date,
        *,
        provider_name: str = "polygon",
        adjusted: bool = True,
        resume: bool = True,
        refresh: bool = False,
        provider: HistoricalMinuteBarProvider | None = None,
        progress: Callable[[dict[str, object]], None] | None = None,
        rebuild_features: bool = True,
    ) -> dict[str, object]:
        if provider_name != "polygon" and provider is None:
            raise ValueError(f"unknown historical provider: {provider_name}")
        runtime_provider = provider or PolygonHistoricalProvider()
        request = HistoricalBarsRequest(
            symbol=symbol,
            start_date=_date(start_date),
            end_date=_date(end_date),
            adjusted=adjusted,
        )
        result = self.ingestor.ingest(
            runtime_provider,
            request,
            resume=resume,
            refresh=refresh,
            progress=progress,
        )
        latest_bar = next(
            (
                pd.Timestamp(row["latest_timestamp"])
                for row in self.store.coverage(symbols=[request.symbol])
                if row["symbol"] == request.symbol
            ),
            None,
        )
        latest_feature = self.store.latest_feature_timestamp(request.symbol)
        features_stale = latest_bar is not None and (latest_feature is None or latest_feature < latest_bar)
        if rebuild_features and (result["status"] != "already_complete" or features_stale):
            result["features"] = self.rebuild_features(start_date=request.start_date.isoformat())
        result["metadata"] = self._refresh_metadata(
            dataset_id="real-market-history-v1",
            source=runtime_provider.metadata.name,
            is_synthetic=False,
        )
        return result

    def download_universe(
        self,
        start_date: str | date,
        end_date: str | date,
        *,
        symbols: Sequence[str] | None = None,
        provider_name: str = "polygon",
        adjusted: bool = True,
        resume: bool = True,
        refresh: bool = False,
        progress: Callable[[dict[str, object]], None] | None = None,
    ) -> dict[str, object]:
        selected = tuple(dict.fromkeys(symbol.upper() for symbol in (symbols or self.config.historical_universe)))
        results = []
        for symbol in selected:
            results.append(self.download(
                symbol,
                start_date,
                end_date,
                provider_name=provider_name,
                adjusted=adjusted,
                resume=resume,
                refresh=refresh,
                progress=progress,
                rebuild_features=False,
            ))
        features = self.rebuild_features(start_date=_date(start_date).isoformat())
        return {"status": "complete", "symbols": list(selected), "downloads": results, "features": features}

    def update_latest(
        self,
        *,
        symbols: Sequence[str] | None = None,
        provider_name: str = "polygon",
        adjusted: bool = True,
        refresh_sessions: int = 5,
        progress: Callable[[dict[str, object]], None] | None = None,
    ) -> dict[str, object]:
        end_date = self.calendar.completed_session_on_or_before()
        coverage = {row["symbol"]: row for row in self.store.coverage()}
        selected = tuple(symbols or self.config.historical_universe)
        starts: dict[str, str] = {}
        for symbol in selected:
            row = coverage.get(symbol.upper())
            if row:
                latest = pd.Timestamp(row["latest_timestamp"]).tz_convert(self.config.market_timezone).date()
                starts[symbol.upper()] = (latest - timedelta(days=max(7, refresh_sessions * 2))).isoformat()
            else:
                starts[symbol.upper()] = (date.fromisoformat(end_date) - timedelta(days=365 * 5 + 7)).isoformat()
        results = []
        for symbol, start in starts.items():
            results.append(self.download(
                symbol,
                start,
                end_date,
                provider_name=provider_name,
                adjusted=adjusted,
                resume=False,
                refresh=True,
                progress=progress,
                rebuild_features=False,
            ))
        features = self.rebuild_features(start_date=min(starts.values()))
        return {"status": "complete", "through": end_date, "downloads": results, "features": features}

    def coverage(self, *, symbols: Sequence[str] | None = None) -> dict[str, object]:
        return {"coverage": self.store.coverage(symbols=symbols), "ingestions": self.store.read_catalog().get("ingestions", {})}

    def validate_data(
        self,
        *,
        symbol: str | None = None,
        start_date: str | None = None,
        end_date: str | None = None,
    ) -> dict[str, object]:
        return self.ingestor.validate_stored(symbol=symbol, start_date=start_date, end_date=end_date).to_dict()

    def rebuild_features(
        self,
        *,
        start_date: str | None = None,
        full: bool = False,
    ) -> dict[str, object]:
        engine = IntradayFeatureEngine(self.config)
        if full or not self.store.exists() or start_date is None:
            months = self.store.available_bar_months()
            if not self.store.bars_exist():
                return {"status": "no_bars", "row_count": 0}
            if months:
                self.store.clear_derived_data()
                history_state: dict[str, pd.DataFrame] = {
                    "volume_stats": pd.DataFrame(),
                    "previous_sessions": pd.DataFrame(),
                }
                summary: dict[str, object] = {"row_count": 0, "first_timestamp": None, "last_timestamp": None}

                def feature_batches():
                    nonlocal history_state
                    for year, month in months:
                        month_start = pd.Timestamp(year=year, month=month, day=1, tz="UTC")
                        month_end = month_start + pd.offsets.MonthBegin(1) - pd.Timedelta(nanoseconds=1)
                        month_bars = self.store.read_bars(start=month_start, end=month_end)
                        if month_bars.empty:
                            continue
                        batch = engine.transform_incremental(month_bars, historical_state=history_state)
                        self.store.write_features(batch)
                        history_state = engine.update_historical_state(history_state, batch)
                        summary["row_count"] = int(summary["row_count"]) + len(batch)
                        summary["first_timestamp"] = summary["first_timestamp"] or batch["timestamp"].min()
                        summary["last_timestamp"] = batch["timestamp"].max()
                        yield batch

                self.memory_repository.build_from_feature_batches(
                    feature_batches(), sample_minutes=self.config.memory_sample_minutes
                )
                feature_count = int(summary["row_count"])
                first_timestamp = pd.Timestamp(summary["first_timestamp"])
                last_timestamp = pd.Timestamp(summary["last_timestamp"])
            else:
                bars = self.store.read_bars()
                features = engine.transform(bars)
                self.store.clear_derived_data()
                self.store.write_features(features)
                self.memory_repository.build_from_features(features, sample_minutes=self.config.memory_sample_minutes)
                feature_count = len(features)
                first_timestamp = features["timestamp"].min()
                last_timestamp = features["timestamp"].max()
            mode = "full"
        else:
            effective_start = self.calendar.session_on_or_after(start_date)
            start_at, _ = self.calendar.session_bounds(effective_start)
            bars = self.store.read_bars(start=start_at)
            if bars.empty:
                return {"status": "no_bars", "row_count": 0}
            history_state = self.store.feature_history_state(end=start_at - pd.Timedelta(nanoseconds=1))
            features = engine.transform_incremental(bars, historical_state=history_state)
            self.store.write_features(features, replace=False)
            self.memory_repository.upsert_from_features(features, sample_minutes=self.config.memory_sample_minutes)
            feature_count = len(features)
            first_timestamp = features["timestamp"].min()
            last_timestamp = features["timestamp"].max()
            mode = "incremental"
        self._replay = None
        self._refresh_metadata()
        return {
            "status": "rebuilt",
            "mode": mode,
            "row_count": feature_count,
            "first_timestamp": first_timestamp.isoformat(),
            "last_timestamp": last_timestamp.isoformat(),
            "feature_version": FEATURE_VERSION,
        }

    def replay_engine(self) -> HistoricalReplayEngine:
        if self._replay is None:
            if not self.store.exists():
                if self.store.bars_exist():
                    self.rebuild_features(full=True)
                else:
                    self.bootstrap_demo()
            features = self.store.read_features()
            metadata = self.store.read_metadata()
            memory = MarketBehavioralMemory(self.memory_repository, self.config)
            self._replay = HistoricalReplayEngine(
                features,
                memory,
                self.config,
                dataset_id=str(metadata.get("dataset_id") or "unknown-dataset"),
                source_is_synthetic=bool(metadata.get("is_synthetic", False)),
                historical_data_quality=str(metadata.get("historical_data_quality") or "unknown"),
            )
        return self._replay

    def evaluator(self) -> RetrievalEvaluator:
        return RetrievalEvaluator(self.replay_engine())

    def batch_evaluator(self) -> BatchRetrievalEvaluator:
        return BatchRetrievalEvaluator(self.evaluator(), calendar=self.calendar)

    def _process_full(
        self,
        bars: pd.DataFrame,
        *,
        dataset_id: str,
        source: str,
        is_synthetic: bool,
    ) -> dict[str, object]:
        self.store.write_bars(bars)
        features = IntradayFeatureEngine(self.config).transform(bars)
        self.store.write_features(features)
        self.memory_repository.build_from_features(features, sample_minutes=self.config.memory_sample_minutes)
        metadata = self._refresh_metadata(dataset_id=dataset_id, source=source, is_synthetic=is_synthetic)
        self._replay = None
        return {"status": "created", **metadata}

    def _refresh_metadata(
        self,
        *,
        dataset_id: str | None = None,
        source: str | None = None,
        is_synthetic: bool | None = None,
        historical_data_quality: str | None = None,
    ) -> dict[str, object]:
        previous = self.store.read_metadata()
        coverage = self.store.coverage()
        feature_summary = self.store.feature_summary()
        synthetic = bool(previous.get("is_synthetic", False)) if is_synthetic is None else is_synthetic
        ingestion_quality = [
            str(item.get("quality_status"))
            for item in (self.store.read_catalog().get("ingestions") or {}).values()
            if isinstance(item, dict) and item.get("quality_status")
        ]
        quality = historical_data_quality or _worst_quality(ingestion_quality) or str(previous.get("historical_data_quality") or ("synthetic" if synthetic else "unknown"))
        metadata: dict[str, object] = {
            "dataset_id": dataset_id or previous.get("dataset_id") or "real-market-history-v1",
            "source": source or previous.get("source") or "unknown",
            "is_synthetic": synthetic,
            "synthetic_label": "SYNTHETIC — NOT REAL MARKET HISTORY" if synthetic else None,
            "feature_version": FEATURE_VERSION,
            "row_count": sum(int(row["row_count"]) for row in coverage),
            "feature_row_count": feature_summary["row_count"],
            "symbols": [str(row["symbol"]) for row in coverage],
            "session_count": feature_summary["session_count"],
            "first_timestamp": min((str(row["earliest_timestamp"]) for row in coverage), default=None),
            "last_timestamp": max((str(row["latest_timestamp"]) for row in coverage), default=None),
            "storage_layout": "symbol/year/month Parquet (Zstandard), queried with DuckDB",
            "calendar": "XNYS",
            "historical_data_quality": quality,
        }
        self.store.write_metadata(metadata)
        return metadata


def _date(value: str | date) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def _worst_quality(statuses: Sequence[str]) -> str | None:
    rank = {"usable": 0, "limited": 1, "rejected": 2}
    return max(statuses, key=lambda item: rank.get(item, 1)) if statuses else None
