import numpy as np
import pandas as pd
import pytest

from neraium_trading.config import TradingConfig
from neraium_trading.data.synthetic import generate_synthetic_bars
from neraium_trading.features import IntradayFeatureEngine


@pytest.fixture(scope="module")
def feature_fixture():
    config = TradingConfig()
    bars = generate_synthetic_bars(config, sessions=5)
    return config, bars, IntradayFeatureEngine(config).transform(bars)


def test_vwap_returns_opening_range_and_previous_day_features(feature_fixture) -> None:
    _, _, features = feature_fixture
    nvda = features[features["symbol"] == "NVDA"]
    first_day = nvda[nvda["session_date"] == nvda["session_date"].min()].reset_index(drop=True)
    first = first_day.iloc[0]
    typical = (first["high"] + first["low"] + first["close"]) / 3
    assert first["vwap"] == pytest.approx(typical)
    assert first["cumulative_session_return"] == pytest.approx(first["close"] / first["open"] - 1)
    at_five = first_day.iloc[5]
    assert at_five["return_5m"] == pytest.approx(at_five["close"] / first_day.iloc[0]["close"] - 1)
    at_fourteen = first_day.iloc[14]
    assert at_fourteen["opening_range_high"] == pytest.approx(first_day.iloc[:15]["high"].max())
    at_sixty = first_day.iloc[60]
    assert at_sixty["opening_range_high"] == pytest.approx(first_day.iloc[:15]["high"].max())
    second_date = sorted(nvda["session_date"].unique())[1]
    second = nvda[nvda["session_date"] == second_date].iloc[0]
    assert second["previous_day_close"] == pytest.approx(first_day.iloc[-1]["close"])
    assert second["gap_from_previous_close"] == pytest.approx(second["open"] / first_day.iloc[-1]["close"] - 1)


def test_relative_market_and_sector_context_are_synchronized(feature_fixture) -> None:
    _, _, features = feature_fixture
    row = features[(features["symbol"] == "NVDA") & (features["minute_of_session"] == 75)].iloc[-1]
    qqq = features[(features["symbol"] == "QQQ") & (features["timestamp"] == row["timestamp"])].iloc[0]
    smh = features[(features["symbol"] == "SMH") & (features["timestamp"] == row["timestamp"])].iloc[0]
    assert row["qqq_relative_performance"] == pytest.approx(
        row["cumulative_session_return"] - qqq["cumulative_session_return"]
    )
    assert row["sector_relative_performance"] == pytest.approx(
        row["cumulative_session_return"] - smh["cumulative_session_return"]
    )


def test_future_bars_do_not_change_features_at_as_of_timestamp(feature_fixture) -> None:
    config, bars, full = feature_fixture
    last_date = sorted(full["session_date"].unique())[-1]
    current = full[
        (full["symbol"] == "NVDA")
        & (full["session_date"] == last_date)
        & (full["minute_of_session"] == 75)
    ].iloc[0]
    cutoff = current["timestamp"]
    prefix_bars = bars[bars["timestamp"] <= cutoff]
    prefix = IntradayFeatureEngine(config).transform(prefix_bars)
    prefix_current = prefix[(prefix["symbol"] == "NVDA") & (prefix["timestamp"] == cutoff)].iloc[0]
    columns = [
        "return_1m",
        "return_5m",
        "return_15m",
        "cumulative_session_return",
        "vwap",
        "relative_volume",
        "realized_volatility_15m",
        "opening_range_high",
        "gap_from_previous_close",
        "spy_relative_performance",
        "qqq_relative_performance",
        "sector_relative_performance",
        "directional_persistence_5m",
    ]
    for column in columns:
        assert prefix_current[column] == pytest.approx(current[column], nan_ok=True), column

    changed = bars.copy()
    future = changed["timestamp"] > cutoff
    changed.loc[future, ["open", "high", "low", "close"]] *= 3
    changed.loc[future, "volume"] *= 100
    changed_features = IntradayFeatureEngine(config).transform(changed)
    changed_current = changed_features[
        (changed_features["symbol"] == "NVDA") & (changed_features["timestamp"] == cutoff)
    ].iloc[0]
    for column in columns:
        assert changed_current[column] == pytest.approx(current[column], nan_ok=True), column


def test_incremental_features_match_full_causal_history(feature_fixture) -> None:
    config, bars, full = feature_fixture
    dates = sorted(full["session_date"].unique())
    changed_session = dates[-2]
    changed_open = pd.Timestamp(changed_session, tz=config.market_timezone)
    prior_bars = bars[bars["timestamp"] < changed_open]
    changed_bars = bars[bars["timestamp"] >= changed_open]
    engine = IntradayFeatureEngine(config)
    prior_features = engine.transform(prior_bars)
    incremental = engine.transform_incremental(changed_bars, historical_features=prior_features)
    expected = full[full["session_date"] >= changed_session].reset_index(drop=True)
    columns = [
        "vwap",
        "relative_volume",
        "previous_day_close",
        "gap_from_previous_close",
        "spy_relative_performance",
        "qqq_relative_performance",
        "sector_relative_performance",
    ]
    assert len(incremental) == len(expected)
    for column in columns:
        assert incremental[column].to_numpy(dtype=float) == pytest.approx(
            expected[column].to_numpy(dtype=float), nan_ok=True
        )
