from pathlib import Path

import pytest

from neraium_trading.config import TradingConfig
from neraium_trading.service import NeraiumTradingService


@pytest.fixture(scope="session")
def demo_service(tmp_path_factory: pytest.TempPathFactory) -> NeraiumTradingService:
    data_dir = tmp_path_factory.mktemp("neraium-market-data")
    service = NeraiumTradingService(TradingConfig(data_dir=Path(data_dir)))
    service.bootstrap_demo(sessions=10)
    return service

