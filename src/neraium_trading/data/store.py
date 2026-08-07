from __future__ import annotations

from collections.abc import Iterable
import json
from pathlib import Path
import re
import shutil

import duckdb
import pandas as pd

from .calendar import USEquityCalendar
from .schema import MarketDataValidationError, validate_bars


class ParquetMarketStore:
    """Month-partitioned Parquet with DuckDB predicate-pushed reads.

    A liquid symbol/month is a useful file size while keeping a five-year,
    twenty-symbol dataset to roughly 1,200 files rather than daily tiny files.
    """

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write_bars(self, frame: pd.DataFrame, *, replace: bool = True) -> None:
        canonical, _ = validate_bars(frame)
        self._write_partitioned("bars", canonical, replace=replace, enforce_identity=True)

    def upsert_bars(self, frame: pd.DataFrame) -> int:
        canonical, _ = validate_bars(frame)
        existing = self.read_bars(
            symbols=canonical["symbol"].unique(),
            start=canonical["timestamp"].min(),
            end=canonical["timestamp"].max(),
        )
        existing_keys = set(zip(existing.get("symbol", []), existing.get("timestamp", []), strict=True))
        incoming_keys = set(zip(canonical["symbol"], canonical["timestamp"], strict=True))
        self._write_partitioned("bars", canonical, replace=False, enforce_identity=True)
        return len(incoming_keys - existing_keys)

    def read_bars(
        self,
        *,
        symbols: Iterable[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        session: str | None = None,
    ) -> pd.DataFrame:
        if session:
            open_at, close_at = USEquityCalendar().session_bounds(session)
            start, end = open_at, close_at - pd.Timedelta(nanoseconds=1)
        return self._read_partitioned("bars", symbols=symbols, start=start, end=end)

    def count_bars(self, *, symbols: Iterable[str] | None = None) -> int:
        paths = self._paths("bars", symbols=symbols)
        if not paths:
            return 0
        return int(duckdb.connect().execute(
            "SELECT count(*) FROM read_parquet(?, union_by_name=true, hive_partitioning=false)",
            [[str(path) for path in paths]],
        ).fetchone()[0])

    def write_features(self, frame: pd.DataFrame, *, replace: bool = True) -> None:
        self._write_partitioned("features", frame, replace=replace, enforce_identity=False)

    def read_features(
        self,
        *,
        symbols: Iterable[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
        session: str | None = None,
    ) -> pd.DataFrame:
        if session:
            open_at, close_at = USEquityCalendar().session_bounds(session)
            start, end = open_at, close_at - pd.Timedelta(nanoseconds=1)
        return self._read_partitioned("features", symbols=symbols, start=start, end=end)

    def coverage(self, *, symbols: Iterable[str] | None = None) -> list[dict[str, object]]:
        paths = self._paths("bars", symbols=symbols)
        if not paths:
            return []
        connection = duckdb.connect()
        columns = {
            row[0]
            for row in connection.execute(
                "DESCRIBE SELECT * FROM read_parquet(?, union_by_name=true, hive_partitioning=false)",
                [[str(path) for path in paths]],
            ).fetchall()
        }
        metadata = self.read_metadata()
        legacy_source = "synthetic" if metadata.get("is_synthetic") else "legacy_unknown"
        legacy_kind = "synthetic" if metadata.get("is_synthetic") else "real"
        source = f"coalesce(source, '{legacy_source}')" if "source" in columns else f"'{legacy_source}'"
        adjustment = "coalesce(adjustment_status, 'unknown')" if "adjustment_status" in columns else "'unknown'"
        data_kind = f"coalesce(data_kind, '{legacy_kind}')" if "data_kind" in columns else f"'{legacy_kind}'"
        rows = connection.execute(
            f"""
            SELECT symbol, min(timestamp) AS earliest_timestamp, max(timestamp) AS latest_timestamp,
                   count(*) AS row_count, count(DISTINCT {source}) AS source_count,
                   string_agg(DISTINCT {source}, ',') AS providers,
                   string_agg(DISTINCT {adjustment}, ',') AS adjustment_statuses,
                   string_agg(DISTINCT {data_kind}, ',') AS data_kinds
            FROM read_parquet(?, union_by_name=true, hive_partitioning=false)
            GROUP BY symbol ORDER BY symbol
            """,
            [[str(path) for path in paths]],
        ).fetchdf()
        result: list[dict[str, object]] = []
        for row in rows.to_dict("records"):
            result.append({
                **row,
                "earliest_timestamp": pd.Timestamp(row["earliest_timestamp"]).isoformat(),
                "latest_timestamp": pd.Timestamp(row["latest_timestamp"]).isoformat(),
                "row_count": int(row["row_count"]),
                "source_count": int(row["source_count"]),
            })
        return result

    def feature_summary(self) -> dict[str, object]:
        paths = self._paths("features")
        if not paths:
            return {"row_count": 0, "session_count": 0, "first_timestamp": None, "last_timestamp": None}
        row = duckdb.connect().execute(
            """SELECT count(*) AS row_count, count(DISTINCT session_date) AS session_count,
                      min(timestamp) AS first_timestamp, max(timestamp) AS last_timestamp
               FROM read_parquet(?, union_by_name=true, hive_partitioning=false)""",
            [[str(path) for path in paths]],
        ).fetchone()
        return {
            "row_count": int(row[0]),
            "session_count": int(row[1]),
            "first_timestamp": pd.Timestamp(row[2]).isoformat() if row[2] is not None else None,
            "last_timestamp": pd.Timestamp(row[3]).isoformat() if row[3] is not None else None,
        }

    def latest_feature_timestamp(self, symbol: str) -> pd.Timestamp | None:
        paths = self._paths("features", symbols=[symbol])
        if not paths:
            return None
        value = duckdb.connect().execute(
            "SELECT max(timestamp) FROM read_parquet(?, union_by_name=true, hive_partitioning=false)",
            [[str(path) for path in paths]],
        ).fetchone()[0]
        return _utc(pd.Timestamp(value)) if value is not None else None

    def feature_history_state(self, *, end: str | pd.Timestamp) -> dict[str, pd.DataFrame]:
        """Return compact causal state needed to extend features after ``end``."""
        paths = self._paths("features", end=end)
        empty_stats = pd.DataFrame(columns=["symbol", "minute_of_session", "volume_sum", "volume_count"])
        empty_previous = pd.DataFrame(columns=["symbol", "session_date", "previous_high", "previous_low", "previous_close"])
        if not paths:
            return {"volume_stats": empty_stats, "previous_sessions": empty_previous}
        path_values = [str(path) for path in paths]
        boundary = _utc(end).to_pydatetime(warn=False)
        connection = duckdb.connect()
        stats = connection.execute(
            """
            SELECT symbol, minute_of_session, sum(cumulative_volume) AS volume_sum,
                   count(cumulative_volume) AS volume_count
            FROM read_parquet(?, union_by_name=true, hive_partitioning=false)
            WHERE timestamp <= ? GROUP BY symbol, minute_of_session
            """,
            [path_values, boundary],
        ).fetchdf()
        previous = connection.execute(
            """
            WITH eligible AS (
                SELECT * FROM read_parquet(?, union_by_name=true, hive_partitioning=false)
                WHERE timestamp <= ?
            ), latest AS (
                SELECT symbol, max(session_date) AS session_date FROM eligible GROUP BY symbol
            )
            SELECT eligible.symbol, eligible.session_date, max(high) AS previous_high,
                   min(low) AS previous_low, arg_max(close, timestamp) AS previous_close
            FROM eligible JOIN latest USING (symbol, session_date)
            GROUP BY eligible.symbol, eligible.session_date
            """,
            [path_values, boundary],
        ).fetchdf()
        return {"volume_stats": stats, "previous_sessions": previous}

    def write_metadata(self, metadata: dict[str, object]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.root / "metadata.json", metadata)

    def read_metadata(self) -> dict[str, object]:
        path = self.root / "metadata.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def write_catalog(self, catalog: dict[str, object]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        _atomic_json(self.root / "catalog.json", catalog)

    def read_catalog(self) -> dict[str, object]:
        path = self.root / "catalog.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"version": 1, "ingestions": {}}

    def exists(self) -> bool:
        return bool(self._paths("features"))

    def bars_exist(self) -> bool:
        return bool(self._paths("bars"))

    def available_bar_months(self) -> list[tuple[int, int]]:
        root = self.root / "bars"
        if any(root.glob("symbol=*/year=*/*.parquet")):
            return []
        months = {
            (
                int(path.parents[1].name.split("=", 1)[1]),
                int(path.parent.name.split("=", 1)[1]),
            )
            for path in root.glob("symbol=*/year=*/month=*/*.parquet")
        }
        return sorted(months)

    def clear_processed_dataset(self) -> None:
        """Clear only Neraium-generated market artifacts under this configured root."""
        for name in ("bars", "features", "memory"):
            path = self.root / name
            if path.exists():
                shutil.rmtree(path)
        for name in ("metadata.json", "catalog.json"):
            path = self.root / name
            if path.exists():
                path.unlink()

    def clear_derived_data(self) -> None:
        for name in ("features", "memory"):
            path = self.root / name
            if path.exists():
                shutil.rmtree(path)

    def _write_partitioned(
        self,
        name: str,
        frame: pd.DataFrame,
        *,
        replace: bool,
        enforce_identity: bool,
    ) -> None:
        if frame.empty:
            return
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        prepared = frame.copy()
        prepared["timestamp"] = timestamps
        prepared["_year"] = timestamps.dt.year
        prepared["_month"] = timestamps.dt.month
        self._migrate_legacy_partitions(name, symbols=prepared["symbol"].astype(str).unique())
        if enforce_identity:
            for symbol, incoming in prepared.groupby("symbol", sort=False):
                self._assert_single_identity(incoming, symbol=str(symbol))
                existing_paths = self._paths(name, symbols=[str(symbol)])
                if existing_paths:
                    existing_identity = pd.read_parquet(
                        existing_paths[0], columns=["source", "adjustment_status", "data_kind"]
                    )
                    self._assert_compatible(existing_identity, incoming, symbol=str(symbol))
        for (symbol, year, month), partition in prepared.groupby(["symbol", "_year", "_month"], sort=True):
            safe_symbol = _safe_symbol(str(symbol))
            path = self.root / name / f"symbol={safe_symbol}" / f"year={int(year)}" / f"month={int(month):02d}" / "part-000.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = partition.drop(columns=["_year", "_month"])
            if path.exists() and not replace:
                existing = pd.read_parquet(path)
                payload = pd.concat([existing, payload], ignore_index=True)
                payload = payload.drop_duplicates(["symbol", "timestamp"], keep="last")
            payload = payload.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
            temporary = path.with_name("part-000.tmp.parquet")
            payload.to_parquet(temporary, index=False, compression="zstd")
            temporary.replace(path)

    @staticmethod
    def _assert_compatible(existing: pd.DataFrame, incoming: pd.DataFrame, *, symbol: str) -> None:
        for column, label in (
            ("data_kind", "real and synthetic data"),
            ("adjustment_status", "differently adjusted data"),
            ("source", "multiple providers"),
        ):
            values = set(existing[column].dropna().astype(str)) | set(incoming[column].dropna().astype(str))
            if len(values) > 1:
                raise MarketDataValidationError([
                    f"refusing to mix {label} for {symbol}: {', '.join(sorted(values))}"
                ])

    @staticmethod
    def _assert_single_identity(frame: pd.DataFrame, *, symbol: str) -> None:
        for column, label in (
            ("data_kind", "real and synthetic data"),
            ("adjustment_status", "differently adjusted data"),
            ("source", "multiple providers"),
        ):
            values = set(frame[column].dropna().astype(str))
            if len(values) > 1:
                raise MarketDataValidationError([
                    f"refusing to mix {label} for {symbol}: {', '.join(sorted(values))}"
                ])

    def _read_partitioned(
        self,
        name: str,
        *,
        symbols: Iterable[str] | None,
        start: str | pd.Timestamp | None,
        end: str | pd.Timestamp | None,
    ) -> pd.DataFrame:
        paths = self._paths(name, symbols=symbols, start=start, end=end)
        if not paths:
            return pd.DataFrame()
        clauses: list[str] = []
        parameters: list[object] = [[str(path) for path in paths]]
        if start is not None:
            clauses.append("timestamp >= ?")
            parameters.append(_utc(start).to_pydatetime(warn=False))
        if end is not None:
            clauses.append("timestamp <= ?")
            parameters.append(_utc(end).to_pydatetime(warn=False))
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT * FROM read_parquet(?, union_by_name=true, hive_partitioning=false)"
            f"{where} ORDER BY symbol, timestamp"
        )
        result = duckdb.connect().execute(query, parameters).fetchdf()
        if name == "bars":
            result = self._with_legacy_bar_columns(result)
        if "timestamp" in result:
            result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
        if "ingestion_timestamp" in result:
            result["ingestion_timestamp"] = pd.to_datetime(result["ingestion_timestamp"], utc=True)
        return result.reset_index(drop=True)

    def _with_legacy_bar_columns(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        metadata = self.read_metadata()
        defaults: dict[str, object] = {
            "vwap": pd.NA,
            "trade_count": pd.NA,
            "source": "synthetic" if metadata.get("is_synthetic") else "legacy_unknown",
            "adjustment_status": "unknown",
            "ingestion_timestamp": pd.NaT,
            "data_kind": "synthetic" if metadata.get("is_synthetic") else "real",
        }
        for column, default in defaults.items():
            if column not in result:
                result[column] = default
            else:
                result[column] = result[column].fillna(default)
        result["vwap"] = pd.to_numeric(result["vwap"], errors="coerce").astype("Float64")
        result["trade_count"] = pd.to_numeric(result["trade_count"], errors="coerce").astype("Int64")
        return result

    def _paths(
        self,
        name: str,
        *,
        symbols: Iterable[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> list[Path]:
        root = self.root / name
        requested = {_safe_symbol(symbol.upper()) for symbol in symbols} if symbols else None
        start_month = _month_key(_utc(start)) if start is not None else None
        end_month = _month_key(_utc(end)) if end is not None else None
        paths: list[Path] = []
        candidates = list(root.glob("symbol=*/year=*/month=*/*.parquet"))
        candidates.extend(root.glob("symbol=*/year=*/*.parquet"))
        for path in candidates:
            monthly = path.parent.name.startswith("month=")
            symbol_parent = path.parents[2] if monthly else path.parents[1]
            year_parent = path.parents[1] if monthly else path.parent
            symbol = symbol_parent.name.split("=", 1)[1]
            if requested is not None and symbol not in requested:
                continue
            year = int(year_parent.name.split("=", 1)[1])
            if monthly:
                key = (year, int(path.parent.name.split("=", 1)[1]))
                if start_month and key < start_month:
                    continue
                if end_month and key > end_month:
                    continue
            elif (start_month and year < start_month[0]) or (end_month and year > end_month[0]):
                continue
            paths.append(path)
        return sorted(paths)

    def _migrate_legacy_partitions(self, name: str, *, symbols: Iterable[str]) -> None:
        requested = {_safe_symbol(symbol.upper()) for symbol in symbols}
        root = self.root / name
        for path in sorted(root.glob("symbol=*/year=*/*.parquet")):
            symbol = path.parents[1].name.split("=", 1)[1]
            if symbol not in requested:
                continue
            frame = pd.read_parquet(path)
            if name == "bars":
                metadata = self.read_metadata()
                frame, _ = validate_bars(
                    frame,
                    default_source="synthetic" if metadata.get("is_synthetic") else "legacy_unknown",
                    default_data_kind="synthetic" if metadata.get("is_synthetic") else "real",
                )
            timestamps = pd.to_datetime(frame["timestamp"], utc=True)
            prepared = frame.assign(_month=timestamps.dt.month)
            year = int(path.parent.name.split("=", 1)[1])
            targets: list[tuple[Path, pd.DataFrame]] = []
            for month, group in prepared.groupby("_month", sort=True):
                target = root / f"symbol={symbol}" / f"year={year}" / f"month={int(month):02d}" / "part-000.parquet"
                payload = group.drop(columns="_month")
                if target.exists():
                    payload = pd.concat([pd.read_parquet(target), payload], ignore_index=True)
                    payload = payload.drop_duplicates(["symbol", "timestamp"], keep="last")
                targets.append((target, payload.sort_values(["symbol", "timestamp"], kind="stable")))
            for target, payload in targets:
                target.parent.mkdir(parents=True, exist_ok=True)
                temporary = target.with_name("part-000.tmp.parquet")
                payload.to_parquet(temporary, index=False, compression="zstd")
                temporary.replace(target)
            path.unlink()


def _utc(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")


def _month_key(timestamp: pd.Timestamp) -> tuple[int, int]:
    return timestamp.year, timestamp.month


def _safe_symbol(symbol: str) -> str:
    if not re.fullmatch(r"[A-Z0-9._-]+", symbol):
        raise ValueError(f"unsupported symbol syntax: {symbol!r}")
    return symbol


def _atomic_json(path: Path, value: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
