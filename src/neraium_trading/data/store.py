from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from .schema import validate_bars


class ParquetMarketStore:
    """Symbol/year-partitioned Parquet storage for minute bars and features."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def write_bars(self, frame: pd.DataFrame, *, replace: bool = True) -> None:
        canonical, _ = validate_bars(frame)
        self._write_partitioned("bars", canonical, replace=replace)

    def read_bars(
        self,
        *,
        symbols: Iterable[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        return self._read_partitioned("bars", symbols=symbols, start=start, end=end)

    def write_features(self, frame: pd.DataFrame, *, replace: bool = True) -> None:
        self._write_partitioned("features", frame, replace=replace)

    def read_features(
        self,
        *,
        symbols: Iterable[str] | None = None,
        start: str | pd.Timestamp | None = None,
        end: str | pd.Timestamp | None = None,
    ) -> pd.DataFrame:
        return self._read_partitioned("features", symbols=symbols, start=start, end=end)

    def write_metadata(self, metadata: dict[str, object]) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "metadata.json").write_text(
            json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
        )

    def read_metadata(self) -> dict[str, object]:
        path = self.root / "metadata.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def exists(self) -> bool:
        return any((self.root / "features").glob("symbol=*/year=*/*.parquet"))

    def _write_partitioned(self, name: str, frame: pd.DataFrame, *, replace: bool) -> None:
        if frame.empty:
            return
        root = self.root / name
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        prepared = frame.copy()
        prepared["timestamp"] = timestamps
        prepared["_year"] = timestamps.dt.year
        for (symbol, year), partition in prepared.groupby(["symbol", "_year"], sort=True):
            path = root / f"symbol={symbol}" / f"year={int(year)}" / "part-000.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            payload = partition.drop(columns="_year")
            if path.exists() and not replace:
                payload = pd.concat([pd.read_parquet(path), payload], ignore_index=True)
                payload = payload.drop_duplicates(["symbol", "timestamp"], keep="last")
            payload.sort_values("timestamp", kind="stable").to_parquet(path, index=False)

    def _read_partitioned(
        self,
        name: str,
        *,
        symbols: Iterable[str] | None,
        start: str | pd.Timestamp | None,
        end: str | pd.Timestamp | None,
    ) -> pd.DataFrame:
        root = self.root / name
        requested = {symbol.upper() for symbol in symbols} if symbols else None
        paths = [
            path
            for path in root.glob("symbol=*/year=*/*.parquet")
            if requested is None or path.parent.parent.name.split("=", 1)[1] in requested
        ]
        if not paths:
            return pd.DataFrame()
        result = pd.concat([pd.read_parquet(path) for path in sorted(paths)], ignore_index=True)
        result["timestamp"] = pd.to_datetime(result["timestamp"], utc=True)
        if start is not None:
            result = result[result["timestamp"] >= _utc(start)]
        if end is not None:
            result = result[result["timestamp"] <= _utc(end)]
        return result.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)


def _utc(value: str | pd.Timestamp) -> pd.Timestamp:
    timestamp = pd.Timestamp(value)
    return timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
