from __future__ import annotations

from collections.abc import Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import TradingConfig
from .data.schema import validate_bars


FEATURE_VERSION = "causal-intraday-features-v1"


class IntradayFeatureEngine:
    """Calculate minute features using only current and earlier observations."""

    def __init__(self, config: TradingConfig) -> None:
        self.config = config

    def transform(self, bars: pd.DataFrame) -> pd.DataFrame:
        canonical, _ = validate_bars(bars)
        symbol_frames = [
            self._symbol_features(group.reset_index(drop=True))
            for _, group in canonical.groupby("symbol", sort=False)
        ]
        result = pd.concat(symbol_frames, ignore_index=True)
        result = result.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
        return self._add_relative_context(result)

    def _symbol_features(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        local = out["timestamp"].dt.tz_convert(ZoneInfo(self.config.market_timezone))
        out["session_date"] = local.dt.strftime("%Y-%m-%d")
        out["minute_of_session"] = local.dt.hour * 60 + local.dt.minute - 570
        grouped = out.groupby("session_date", sort=False, group_keys=False)
        out["return_1m"] = grouped["close"].pct_change(fill_method=None)
        for window in (5, 15, 30):
            out[f"return_{window}m"] = grouped["close"].pct_change(window, fill_method=None)
        session_open = grouped["open"].transform("first")
        out["cumulative_session_return"] = out["close"] / session_open - 1.0

        typical = (out["high"] + out["low"] + out["close"]) / 3.0
        out["cumulative_volume"] = grouped["volume"].cumsum()
        dollar_volume = (typical * out["volume"]).groupby(out["session_date"], sort=False).cumsum()
        out["vwap"] = dollar_volume / out["cumulative_volume"].replace(0, np.nan)
        out["distance_from_vwap"] = out["close"] / out["vwap"] - 1.0

        out["rolling_volume_5m"] = grouped["volume"].transform(
            lambda values: values.rolling(5, min_periods=1).sum()
        )
        prior_rolling_mean = grouped["rolling_volume_5m"].transform(
            lambda values: values.shift(1).rolling(20, min_periods=3).mean()
        )
        out["rolling_volume_ratio"] = out["rolling_volume_5m"] / prior_rolling_mean
        prior_cumulative_mean = out.groupby("minute_of_session", sort=False)["cumulative_volume"].transform(
            lambda values: values.shift(1).expanding(min_periods=1).mean()
        )
        out["relative_volume"] = out["cumulative_volume"] / prior_cumulative_mean

        out["realized_volatility_15m"] = grouped["return_1m"].transform(
            lambda values: values.rolling(15, min_periods=5).std(ddof=0) * np.sqrt(390)
        )
        opening = out["minute_of_session"] < self.config.opening_range_minutes
        opening_high = out["high"].where(opening).groupby(out["session_date"], sort=False).cummax()
        opening_low = out["low"].where(opening).groupby(out["session_date"], sort=False).cummin()
        out["opening_range_high"] = opening_high.groupby(out["session_date"], sort=False).ffill()
        out["opening_range_low"] = opening_low.groupby(out["session_date"], sort=False).ffill()
        out["distance_from_opening_range_high"] = out["close"] / out["opening_range_high"] - 1.0
        out["distance_from_opening_range_low"] = out["close"] / out["opening_range_low"] - 1.0

        daily = grouped.agg(
            session_open=("open", "first"),
            session_high=("high", "max"),
            session_low=("low", "min"),
            session_close=("close", "last"),
        )
        daily["previous_day_high"] = daily["session_high"].shift(1)
        daily["previous_day_low"] = daily["session_low"].shift(1)
        daily["previous_day_close"] = daily["session_close"].shift(1)
        previous = daily[["previous_day_high", "previous_day_low", "previous_day_close"]]
        out = out.join(previous, on="session_date")
        out["gap_from_previous_close"] = session_open / out["previous_day_close"] - 1.0
        out["distance_from_previous_day_high"] = out["close"] / out["previous_day_high"] - 1.0
        out["distance_from_previous_day_low"] = out["close"] / out["previous_day_low"] - 1.0
        out["distance_from_previous_day_close"] = out["close"] / out["previous_day_close"] - 1.0

        signs = np.sign(out["return_1m"].fillna(0.0))
        out["directional_persistence_5m"] = signs.groupby(out["session_date"], sort=False).transform(
            lambda values: values.rolling(5, min_periods=3).mean().abs()
        )
        above = (out["close"] >= out["vwap"]).astype(float)
        out["above_vwap_ratio_5m"] = above.groupby(out["session_date"], sort=False).transform(
            lambda values: values.rolling(5, min_periods=1).mean()
        )
        angle = 2.0 * np.pi * out["minute_of_session"] / 390.0
        out["time_of_day_sin"] = np.sin(angle)
        out["time_of_day_cos"] = np.cos(angle)
        return out

    def _add_relative_context(self, frame: pd.DataFrame) -> pd.DataFrame:
        out = frame.copy()
        context_columns = ["cumulative_session_return", "return_5m", "realized_volatility_15m"]
        for context_symbol, prefix in (
            (self.config.broad_market_symbol, "spy"),
            (self.config.growth_market_symbol, "qqq"),
        ):
            context = out[out["symbol"] == context_symbol].set_index("timestamp")
            for column in context_columns:
                lookup = context[column] if column in context else pd.Series(dtype=float)
                out[f"{prefix}_{column}"] = out["timestamp"].map(lookup)
            out[f"{prefix}_relative_performance"] = (
                out["cumulative_session_return"] - out[f"{prefix}_cumulative_session_return"]
            )

        out["sector_symbol"] = out["symbol"].map(self.config.sector_by_symbol).astype("string")
        out["sector_cumulative_session_return"] = np.nan
        out["sector_return_5m"] = np.nan
        out["sector_realized_volatility_15m"] = np.nan
        for symbol, sector in self.config.sector_by_symbol.items():
            mask = out["symbol"] == symbol
            sector_frame = out[out["symbol"] == sector].set_index("timestamp")
            for column in context_columns:
                target = f"sector_{column}"
                out.loc[mask, target] = out.loc[mask, "timestamp"].map(sector_frame[column]).to_numpy()
        out["sector_relative_performance"] = (
            out["cumulative_session_return"] - out["sector_cumulative_session_return"]
        )
        out["feature_version"] = FEATURE_VERSION
        return out


def finite_feature_values(row: Mapping[str, object], columns: list[str]) -> dict[str, float | None]:
    values: dict[str, float | None] = {}
    for column in columns:
        raw = row.get(column)
        values[column] = float(raw) if raw is not None and pd.notna(raw) and np.isfinite(float(raw)) else None
    return values
