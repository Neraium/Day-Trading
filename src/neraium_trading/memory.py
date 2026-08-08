from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from neraium_intelligence import (
    FeatureSpec,
    MemoryMatch,
    MemoryQuery,
    MemoryRecord,
    SimilarityResult,
    WeightedSimilarityEngine,
)

from .config import TradingConfig
from .models import MarketBehavioralState
from .state import MEMORY_FEATURE_COLUMNS


MEMORY_ALGORITHM_VERSION = "market-context-weighted-distance-v1"


MARKET_FEATURE_SPECS = [
    FeatureSpec(name="minute_of_session", weight=0.12, scale=45.0, label="time since market open", required=True),
    FeatureSpec(name="return_5m", weight=0.07, scale=0.008, label="five-minute return", required=True),
    FeatureSpec(name="return_15m", weight=0.05, scale=0.015, label="fifteen-minute return"),
    FeatureSpec(name="cumulative_session_return", weight=0.08, scale=0.025, label="session return", required=True),
    FeatureSpec(name="distance_from_vwap", weight=0.09, scale=0.012, label="VWAP distance", required=True),
    FeatureSpec(name="relative_volume", weight=0.08, scale=0.75, label="relative volume"),
    FeatureSpec(name="rolling_volume_ratio", weight=0.04, scale=0.8, label="recent volume behavior"),
    FeatureSpec(name="realized_volatility_15m", weight=0.07, scale=0.20, label="realized volatility"),
    FeatureSpec(name="distance_from_opening_range_high", weight=0.05, scale=0.02, label="opening-range high position"),
    FeatureSpec(name="distance_from_opening_range_low", weight=0.05, scale=0.02, label="opening-range low position"),
    FeatureSpec(name="gap_from_previous_close", weight=0.05, scale=0.025, label="overnight gap context"),
    FeatureSpec(name="spy_relative_performance", weight=0.06, scale=0.015, label="SPY-relative performance"),
    FeatureSpec(name="qqq_relative_performance", weight=0.06, scale=0.015, label="QQQ-relative performance"),
    FeatureSpec(name="sector_relative_performance", weight=0.05, scale=0.015, label="sector-relative performance"),
    FeatureSpec(name="spy_return_5m", weight=0.03, scale=0.008, label="SPY five-minute context"),
    FeatureSpec(name="qqq_return_5m", weight=0.03, scale=0.008, label="QQQ five-minute context"),
    FeatureSpec(name="sector_return_5m", weight=0.03, scale=0.01, label="sector five-minute context"),
    FeatureSpec(name="directional_persistence_5m", weight=0.02, scale=0.5, label="movement persistence"),
    FeatureSpec(name="above_vwap_ratio_5m", weight=0.03, scale=0.5, label="VWAP relationship persistence"),
]


@dataclass(frozen=True)
class RetrievalDiagnosticResult:
    """Production retrieval plus the scored universe used for evaluation."""

    retrieval: SimilarityResult
    query: MemoryQuery
    candidates: list[MemoryRecord]
    comparable_matches: list[MemoryMatch]


@dataclass(frozen=True)
class _CandidateIndex:
    """Reusable, frame-order-preserving metadata for one symbol."""

    timestamp_nanoseconds: np.ndarray
    session_dates: np.ndarray
    minutes_since_open: np.ndarray
    records: tuple[MemoryRecord, ...]


class ParquetBehavioralMemoryRepository:
    """Persistent market-state memory; the shared engine owns comparison logic."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._frame: pd.DataFrame | None = None
        self._candidate_indexes: dict[str, _CandidateIndex] = {}

    def build_from_features(self, features: pd.DataFrame, *, sample_minutes: int = 5) -> None:
        sampled = self._sample_features(features, sample_minutes=sample_minutes)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        sampled.to_parquet(self.path, index=False)
        self._frame = sampled
        self._candidate_indexes.clear()

    def upsert_from_features(self, features: pd.DataFrame, *, sample_minutes: int = 5) -> None:
        sampled = self._sample_features(features, sample_minutes=sample_minutes)
        current = self.frame
        updated = pd.concat([current, sampled], ignore_index=True)
        updated = updated.drop_duplicates(["symbol", "timestamp"], keep="last")
        updated = updated.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        updated.to_parquet(self.path, index=False, compression="zstd")
        self._frame = updated
        self._candidate_indexes.clear()

    def build_from_feature_batches(self, batches, *, sample_minutes: int = 5) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(".tmp.parquet")
        writer: pq.ParquetWriter | None = None
        try:
            for features in batches:
                sampled = self._sample_features(features, sample_minutes=sample_minutes)
                if sampled.empty:
                    continue
                table = pa.Table.from_pandas(sampled, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                writer.write_table(table)
        finally:
            if writer is not None:
                writer.close()
        if writer is None:
            raise ValueError("feature batches contained no memory samples")
        temporary.replace(self.path)
        self._frame = None
        self._candidate_indexes.clear()

    @staticmethod
    def _sample_features(features: pd.DataFrame, *, sample_minutes: int) -> pd.DataFrame:
        sampled = features[
            (features["minute_of_session"] >= 15)
            & (features["minute_of_session"] % max(1, sample_minutes) == 0)
        ].copy()
        keep = [
            "symbol",
            "timestamp",
            "session_date",
            "close",
            "vwap",
            "opening_range_high",
            "opening_range_low",
            *MEMORY_FEATURE_COLUMNS,
        ]
        return sampled.loc[:, list(dict.fromkeys(keep))]

    def append(self, records: Sequence[MemoryRecord]) -> None:
        rows = [
            {
                "symbol": record.subject,
                "timestamp": record.observed_at,
                "session_date": record.session_key,
                **record.features,
                **record.payload,
            }
            for record in records
        ]
        current = self.frame
        updated = pd.concat([current, pd.DataFrame(rows)], ignore_index=True)
        updated = updated.drop_duplicates(["symbol", "timestamp"], keep="last")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        updated.to_parquet(self.path, index=False)
        self._frame = updated
        self._candidate_indexes.clear()

    def before(self, observed_at: datetime, *, subject: str | None = None) -> list[MemoryRecord]:
        frame = self.frame
        timestamp = pd.Timestamp(observed_at)
        timestamp = timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
        eligible = frame[frame["timestamp"] < timestamp]
        if subject:
            eligible = eligible[eligible["symbol"] == subject]
        return [self._record(row) for _, row in eligible.iterrows()]

    @property
    def frame(self) -> pd.DataFrame:
        if self._frame is None:
            if not self.path.exists():
                return pd.DataFrame(columns=["symbol", "timestamp", "session_date", *MEMORY_FEATURE_COLUMNS])
            self._frame = pd.read_parquet(self.path)
            self._frame["timestamp"] = pd.to_datetime(self._frame["timestamp"], utc=True)
        return self._frame

    def candidates_for(self, state: MarketBehavioralState, *, time_tolerance: int = 60) -> list[MemoryRecord]:
        timestamp = pd.Timestamp(state.timestamp)
        timestamp = (
            timestamp.tz_localize("UTC")
            if timestamp.tzinfo is None
            else timestamp.tz_convert("UTC")
        )
        index = self._candidate_index(state.symbol)
        eligible = (
            (index.timestamp_nanoseconds < timestamp.value)
            & (index.session_dates != state.session_date)
            & (
                np.abs(index.minutes_since_open - state.minutes_since_open)
                <= time_tolerance
            )
        )
        return [index.records[position] for position in np.flatnonzero(eligible)]

    def _candidate_index(self, symbol: str) -> _CandidateIndex:
        cached = self._candidate_indexes.get(symbol)
        if cached is not None:
            return cached
        frame = self.frame
        symbol_frame = frame[frame["symbol"] == symbol]
        cached = _CandidateIndex(
            timestamp_nanoseconds=pd.DatetimeIndex(symbol_frame["timestamp"])
            .as_unit("ns")
            .asi8,
            session_dates=symbol_frame["session_date"].to_numpy(copy=False),
            minutes_since_open=pd.to_numeric(
                symbol_frame["minute_of_session"], errors="coerce"
            ).to_numpy(dtype=float),
            records=tuple(self._records(symbol_frame)),
        )
        self._candidate_indexes[symbol] = cached
        return cached

    @staticmethod
    def _records(frame: pd.DataFrame):
        """Construct records in frame order without allocating a Series per row."""

        positions = {column: position for position, column in enumerate(frame.columns)}

        def value(row: tuple[object, ...], column: str) -> object:
            position = positions.get(column)
            return row[position] if position is not None else None

        for row in frame.itertuples(index=False, name=None):
            symbol = value(row, "symbol")
            timestamp = value(row, "timestamp")
            session_date = value(row, "session_date")
            yield MemoryRecord(
                record_id=f"{symbol}:{pd.Timestamp(timestamp).isoformat()}",
                subject=str(symbol),
                observed_at=pd.Timestamp(timestamp).to_pydatetime(),
                session_key=str(session_date),
                features={
                    name: _number(value(row, name))
                    for name in MEMORY_FEATURE_COLUMNS
                },
                context={
                    "minute_of_session": int(value(row, "minute_of_session"))
                },
                payload={
                    key: number
                    for key in (
                        "close",
                        "vwap",
                        "opening_range_high",
                        "opening_range_low",
                    )
                    if (number := _number(value(row, key))) is not None
                },
            )

    @staticmethod
    def _record(row: pd.Series) -> MemoryRecord:
        features = {
            name: _number(row.get(name))
            for name in MEMORY_FEATURE_COLUMNS
        }
        return MemoryRecord(
            record_id=f"{row['symbol']}:{pd.Timestamp(row['timestamp']).isoformat()}",
            subject=str(row["symbol"]),
            observed_at=pd.Timestamp(row["timestamp"]).to_pydatetime(),
            session_key=str(row["session_date"]),
            features=features,
            context={"minute_of_session": int(row["minute_of_session"])},
            payload={
                key: value
                for key in ("close", "vwap", "opening_range_high", "opening_range_low")
                if (value := _number(row.get(key))) is not None
            },
        )


class MarketBehavioralMemory:
    def __init__(self, repository: ParquetBehavioralMemoryRepository, config: TradingConfig) -> None:
        self.repository = repository
        self.config = config
        self.similarity = WeightedSimilarityEngine(MARKET_FEATURE_SPECS, minimum_supported_weight=0.68)

    def retrieve(self, state: MarketBehavioralState, *, limit: int | None = None) -> SimilarityResult:
        requested = limit or self.config.match_limit
        query = self._query(state)
        candidates = self.repository.candidates_for(state)
        broad = self.similarity.retrieve(query, candidates, limit=max(requested * 5, requested))
        return self._diversify(broad, requested)

    def diagnostic_retrieval(
        self,
        state: MarketBehavioralState,
        *,
        limit: int = 18,
    ) -> RetrievalDiagnosticResult:
        """Expose retrieval's full scored candidate universe without changing ranking.

        The shared engine already compares every eligible candidate before sorting and
        applying its result limit. Asking it to retain the complete result therefore
        provides the exact distribution without a second similarity implementation.
        The production broad-result limit and session-diversification step are then
        applied unchanged to produce the recorded neighborhood.
        """

        requested = max(0, int(limit))
        query = self._query(state)
        candidates = self.repository.candidates_for(state)
        full = self.similarity.retrieve(query, candidates, limit=len(candidates))
        broad_limit = max(requested * 5, requested)
        broad = full.model_copy(update={"matches": full.matches[:broad_limit]})
        return RetrievalDiagnosticResult(
            retrieval=self._diversify(broad, requested),
            query=query,
            candidates=candidates,
            comparable_matches=full.matches,
        )

    @staticmethod
    def _query(state: MarketBehavioralState) -> MemoryQuery:
        return MemoryQuery(
            subject=state.symbol,
            observed_at=state.timestamp,
            session_key=state.session_date,
            features=state.memory_features,
            context={"time_of_day": state.time_of_day},
        )

    @staticmethod
    def _diversify(broad: SimilarityResult, requested: int) -> SimilarityResult:
        # A range of dates is more informative than many adjacent states from one day.
        diverse: list[MemoryMatch] = []
        seen_sessions: set[str | None] = set()
        for match in broad.matches:
            if match.record.session_key in seen_sessions:
                continue
            seen_sessions.add(match.record.session_key)
            diverse.append(match)
            if len(diverse) >= requested:
                break
        return broad.model_copy(update={"matches": diverse, "algorithm_version": MEMORY_ALGORITHM_VERSION})


def _number(value: object) -> float | None:
    return None if value is None or pd.isna(value) else float(value)
