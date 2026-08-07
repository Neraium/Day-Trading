from __future__ import annotations

from collections.abc import Mapping
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from .config import TradingConfig
from .data.schema import validate_bars


FEATURE_VERSION = "causal-intraday-features-v2"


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

    def transform_incremental(
        self,
        bars: pd.DataFrame,
        *,
        historical_features: pd.DataFrame | None = None,
        historical_state: Mapping[str, pd.DataFrame] | None = None,
    ) -> pd.DataFrame:
        """Build only new/refreshed sessions using prior features as causal state.

        ``historical_features`` is forcibly truncated before the first input bar,
        so future feature rows can never become baselines for an earlier replay.
        """

        canonical, _ = validate_bars(bars)
        if canonical.empty:
            return pd.DataFrame()
        cutoff = canonical["timestamp"].min()
        history = historical_features.copy() if historical_features is not None else pd.DataFrame()
        if not history.empty:
            history["timestamp"] = pd.to_datetime(history["timestamp"], utc=True)
            history = history[history["timestamp"] < cutoff]
        symbol_frames: list[pd.DataFrame] = []
        for symbol, group in canonical.groupby("symbol", sort=False):
            prior = history[history["symbol"] == symbol] if not history.empty else None
            compact = self._compact_state_for_symbol(historical_state, symbol)
            symbol_frames.append(self._symbol_features(group.reset_index(drop=True), prior=prior, prior_state=compact))
        return self._add_relative_context(
            pd.concat(symbol_frames, ignore_index=True).sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
        )

    @staticmethod
    def update_historical_state(
        state: Mapping[str, pd.DataFrame] | None,
        features: pd.DataFrame,
    ) -> dict[str, pd.DataFrame]:
        prior_stats = state.get("volume_stats", pd.DataFrame()) if state else pd.DataFrame()
        additions = (
            features.groupby(["symbol", "minute_of_session"], as_index=False)["cumulative_volume"]
            .agg(volume_sum="sum", volume_count="count")
        )
        if prior_stats.empty:
            stats = additions
        else:
            stats = (
                pd.concat([prior_stats, additions], ignore_index=True)
                .groupby(["symbol", "minute_of_session"], as_index=False)[["volume_sum", "volume_count"]]
                .sum()
            )
        latest_date = features.groupby("symbol", sort=False)["session_date"].transform("max")
        latest = features[features["session_date"] == latest_date]
        previous = (
            latest.sort_values("timestamp")
            .groupby(["symbol", "session_date"], as_index=False)
            .agg(previous_high=("high", "max"), previous_low=("low", "min"), previous_close=("close", "last"))
        )
        prior_previous = state.get("previous_sessions", pd.DataFrame()) if state else pd.DataFrame()
        if not prior_previous.empty:
            prior_previous = prior_previous[~prior_previous["symbol"].isin(previous["symbol"])]
            previous = pd.concat([prior_previous, previous], ignore_index=True)
        return {"volume_stats": stats, "previous_sessions": previous}

    @staticmethod
    def _compact_state_for_symbol(
        historical_state: Mapping[str, pd.DataFrame] | None,
        symbol: str,
    ) -> dict[str, object] | None:
        if not historical_state:
            return None
        stats = historical_state.get("volume_stats", pd.DataFrame())
        previous = historical_state.get("previous_sessions", pd.DataFrame())
        return {
            "volume_stats": stats[stats["symbol"] == symbol] if not stats.empty else pd.DataFrame(),
            "previous_session": previous[previous["symbol"] == symbol].iloc[-1] if not previous.empty and (previous["symbol"] == symbol).any() else None,
        }

    def _symbol_features(
        self,
        frame: pd.DataFrame,
        prior: pd.DataFrame | None = None,
        prior_state: dict[str, object] | None = None,
    ) -> pd.DataFrame:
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
        minute_vwap = pd.to_numeric(out.get("vwap"), errors="coerce") if "vwap" in out else typical
        minute_vwap = minute_vwap.fillna(typical)
        out["cumulative_volume"] = grouped["volume"].cumsum()
        dollar_volume = (minute_vwap * out["volume"]).groupby(out["session_date"], sort=False).cumsum()
        out["vwap"] = dollar_volume / out["cumulative_volume"].replace(0, np.nan)
        out["distance_from_vwap"] = out["close"] / out["vwap"] - 1.0

        out["rolling_volume_5m"] = grouped["volume"].transform(
            lambda values: values.rolling(5, min_periods=1).sum()
        )
        prior_rolling_mean = grouped["rolling_volume_5m"].transform(
            lambda values: values.shift(1).rolling(20, min_periods=3).mean()
        )
        out["rolling_volume_ratio"] = out["rolling_volume_5m"] / prior_rolling_mean
        compact_stats = prior_state.get("volume_stats") if prior_state else None
        has_compact_stats = isinstance(compact_stats, pd.DataFrame) and not compact_stats.empty
        if (prior is None or prior.empty) and not has_compact_stats:
            prior_cumulative_mean = out.groupby("minute_of_session", sort=False)["cumulative_volume"].transform(
                lambda values: values.shift(1).expanding(min_periods=1).mean()
            )
        else:
            prior_cumulative_mean = pd.Series(np.nan, index=out.index, dtype=float)
            if has_compact_stats:
                stats = compact_stats.set_index("minute_of_session")[["volume_sum", "volume_count"]].rename(
                    columns={"volume_sum": "sum", "volume_count": "count"}
                )
            else:
                stats = prior.groupby("minute_of_session", sort=False)["cumulative_volume"].agg(["sum", "count"])
            for minute, indexes in out.groupby("minute_of_session", sort=False).groups.items():
                values = out.loc[indexes, "cumulative_volume"].astype(float)
                prior_sum = float(stats.loc[minute, "sum"]) if minute in stats.index else 0.0
                prior_count = int(stats.loc[minute, "count"]) if minute in stats.index else 0
                running_sum = values.shift(1).fillna(0.0).cumsum() + prior_sum
                counts = pd.Series(np.arange(len(values)) + prior_count, index=values.index)
                prior_cumulative_mean.loc[indexes] = running_sum / counts.replace(0, np.nan)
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
        previous_state = prior_state.get("previous_session") if prior_state else None
        if previous_state is not None:
            first_session = daily.index[0]
            daily.loc[first_session, "previous_day_high"] = previous_state["previous_high"]
            daily.loc[first_session, "previous_day_low"] = previous_state["previous_low"]
            daily.loc[first_session, "previous_day_close"] = previous_state["previous_close"]
        elif prior is not None and not prior.empty:
            prior_last_session = prior[prior["session_date"] == prior["session_date"].max()]
            first_session = daily.index[0]
            daily.loc[first_session, "previous_day_high"] = prior_last_session["high"].max()
            daily.loc[first_session, "previous_day_low"] = prior_last_session["low"].min()
            daily.loc[first_session, "previous_day_close"] = prior_last_session.sort_values("timestamp").iloc[-1]["close"]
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
