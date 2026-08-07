from pathlib import Path

import pandas as pd

from neraium_trading.config import TradingConfig
from neraium_trading.data.synthetic import SYNTHETIC_DATASET_ID, generate_synthetic_bars
from neraium_trading.service import NeraiumTradingService
from neraium_trading.state import MEMORY_FEATURE_COLUMNS


def test_march_replay_cannot_use_april_memory_or_future_statistics(tmp_path: Path) -> None:
    config = TradingConfig(
        data_dir=tmp_path,
        watchlist=("NVDA",),
        context_symbols=("SPY", "QQQ", "SMH"),
        sector_by_symbol={"NVDA": "SMH"},
    )
    bars = generate_synthetic_bars(config, start="2024-02-20", sessions=45)
    service = NeraiumTradingService(config)
    service._process_full(
        bars,
        dataset_id=SYNTHETIC_DATASET_ID,
        source="chronology fixture",
        is_synthetic=True,
    )
    replay = service.replay_engine()
    march_date = next(value for value in replay.dates("NVDA") if value == "2024-03-20")
    before = replay.snapshot("NVDA", march_date, 75)

    memory = service.memory_repository.frame.copy()
    april = pd.to_datetime(memory["timestamp"], utc=True) >= pd.Timestamp("2024-04-01T00:00:00Z")
    assert april.any(), "fixture must contain future April memory"
    memory.loc[april, MEMORY_FEATURE_COLUMNS] = -999.0
    memory.to_parquet(service.memory_repository.path, index=False)
    service.memory_repository._frame = None
    service._replay = None

    after = service.replay_engine().snapshot("NVDA", march_date, 75)
    assert after.state == before.state
    assert [item["reference_id"] for item in after.historical_matches] == [
        item["reference_id"] for item in before.historical_matches
    ]
    assert [item["similarity"] for item in after.historical_matches] == [
        item["similarity"] for item in before.historical_matches
    ]
    assert all(pd.Timestamp(item["timestamp"]) < pd.Timestamp(before.timestamp) for item in after.historical_matches)
