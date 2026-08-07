from __future__ import annotations

from pathlib import Path
from typing import Sequence

from .config import TradingConfig
from .data.providers import HistoricalFileProvider
from .data.store import ParquetMarketStore
from .data.synthetic import SYNTHETIC_DATASET_ID, generate_synthetic_bars
from .evaluation import RetrievalEvaluator
from .features import FEATURE_VERSION, IntradayFeatureEngine
from .memory import ParquetBehavioralMemoryRepository, MarketBehavioralMemory
from .replay import HistoricalReplayEngine


class NeraiumTradingService:
    def __init__(self, config: TradingConfig | None = None) -> None:
        self.config = config or TradingConfig()
        self.store = ParquetMarketStore(self.config.data_dir)
        self.memory_repository = ParquetBehavioralMemoryRepository(
            self.config.data_dir / "memory" / "states.parquet"
        )
        self._replay: HistoricalReplayEngine | None = None

    def bootstrap_demo(self, *, force: bool = False, sessions: int = 42) -> dict[str, object]:
        memory_path = self.config.data_dir / "memory" / "states.parquet"
        if self.store.exists() and memory_path.exists() and not force:
            metadata = self.store.read_metadata()
            return {"status": "existing", **metadata}
        bars = generate_synthetic_bars(self.config, sessions=sessions)
        return self._process(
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
    ) -> dict[str, object]:
        bars = HistoricalFileProvider(paths, assumed_timezone=assumed_timezone).load_bars()
        dataset_id = "historical-files:" + ",".join(sorted(Path(path).name for path in paths))
        return self._process(bars, dataset_id=dataset_id, source="user-supplied historical files", is_synthetic=False)

    def replay_engine(self) -> HistoricalReplayEngine:
        if self._replay is None:
            if not self.store.exists():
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
            )
        return self._replay

    def evaluator(self) -> RetrievalEvaluator:
        return RetrievalEvaluator(self.replay_engine())

    def _process(
        self,
        bars: object,
        *,
        dataset_id: str,
        source: str,
        is_synthetic: bool,
    ) -> dict[str, object]:
        self.store.write_bars(bars)  # type: ignore[arg-type]
        features = IntradayFeatureEngine(self.config).transform(bars)  # type: ignore[arg-type]
        self.store.write_features(features)
        self.memory_repository.build_from_features(
            features, sample_minutes=self.config.memory_sample_minutes
        )
        metadata: dict[str, object] = {
            "dataset_id": dataset_id,
            "source": source,
            "is_synthetic": is_synthetic,
            "synthetic_label": "SYNTHETIC — NOT REAL MARKET HISTORY" if is_synthetic else None,
            "feature_version": FEATURE_VERSION,
            "row_count": len(bars),  # type: ignore[arg-type]
            "feature_row_count": len(features),
            "symbols": sorted(features["symbol"].unique().tolist()),
            "session_count": int(features["session_date"].nunique()),
            "first_timestamp": features["timestamp"].min().isoformat(),
            "last_timestamp": features["timestamp"].max().isoformat(),
        }
        self.store.write_metadata(metadata)
        self._replay = None
        return {"status": "created", **metadata}
