from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Sequence

import pandas as pd

from .schema import validate_bars


class MarketDataProvider(ABC):
    """Provider boundary for historical files and future live/API adapters."""

    @abstractmethod
    def load_bars(self) -> pd.DataFrame:
        """Return canonical, validated minute bars."""


class HistoricalFileProvider(MarketDataProvider):
    def __init__(
        self,
        paths: Sequence[str | Path],
        *,
        assumed_timezone: str = "America/New_York",
    ) -> None:
        self.paths = [Path(path) for path in paths]
        self.assumed_timezone = assumed_timezone

    def load_bars(self) -> pd.DataFrame:
        frames: list[pd.DataFrame] = []
        for path in self.paths:
            suffix = path.suffix.lower()
            if suffix == ".csv":
                frame = pd.read_csv(path)
            elif suffix in {".parquet", ".pq"}:
                frame = pd.read_parquet(path)
            else:
                raise ValueError(f"unsupported market-data file: {path}")
            if "symbol" not in frame.columns:
                frame["symbol"] = path.stem.split("_")[0].upper()
            frames.append(frame)
        if not frames:
            raise ValueError("at least one CSV or Parquet path is required")
        result, _ = validate_bars(
            pd.concat(frames, ignore_index=True), assumed_timezone=self.assumed_timezone
        )
        return result

