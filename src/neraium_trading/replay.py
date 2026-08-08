from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .config import TradingConfig
from .evidence import MarketEvidencePackageFactory
from .memory import MarketBehavioralMemory
from .models import MarketBehavioralState, ReplaySnapshot
from .outcomes import HistoricalOutcomeCalculator, summarize_outcomes
from .state import MarketStateBuilder


class HistoricalReplayEngine:
    """Chronological, stateless replay with a strict as-of boundary."""

    def __init__(
        self,
        features: pd.DataFrame,
        memory: MarketBehavioralMemory,
        config: TradingConfig,
        *,
        dataset_id: str,
        source_is_synthetic: bool,
        historical_data_quality: str = "unknown",
    ) -> None:
        self.features = features.sort_values(["symbol", "timestamp"], kind="stable").reset_index(drop=True)
        self._session_bounds = _session_bounds(self.features)
        self._dates_by_symbol: dict[str, list[str]] = {}
        for symbol, session_date in self._session_bounds:
            self._dates_by_symbol.setdefault(symbol, []).append(session_date)
        self.memory = memory
        self.config = config
        self.dataset_id = dataset_id
        self.source_is_synthetic = source_is_synthetic
        self.historical_data_quality = historical_data_quality
        self.state_builder = MarketStateBuilder()
        self.outcomes = HistoricalOutcomeCalculator(
            self.features,
            config.outcome_windows,
            features_are_sorted=True,
            session_bounds=self._session_bounds,
        )
        self.evidence = MarketEvidencePackageFactory()

    def dates(self, symbol: str) -> list[str]:
        return list(self._dates_by_symbol.get(symbol.upper(), ()))

    def snapshot(self, symbol: str, session_date: str, index: int) -> ReplaySnapshot:
        symbol = symbol.upper()
        session = self._session(symbol, session_date)
        if session.empty:
            raise ValueError(f"no replay data for {symbol} on {session_date}")
        bounded_index, state = self._state_from_session(session, index)
        retrieval = self.memory.retrieve(state)
        outcomes = [self.outcomes.for_match(match) for match in retrieval.matches]
        package = self.evidence.build(
            state=state,
            matches=retrieval.matches,
            outcomes=outcomes,
            dataset_id=self.dataset_id,
        )
        serialized_matches = [
            _serialize_match(match, outcomes[position] if position < len(outcomes) else {})
            for position, match in enumerate(retrieval.matches)
        ]
        return ReplaySnapshot(
            symbol=symbol,
            session_date=session_date,
            index=bounded_index,
            total_steps=len(session),
            timestamp=state.timestamp,
            state=state,
            historical_matches=serialized_matches,
            outcome_summary=summarize_outcomes(outcomes),
            evidence_package=package.model_dump(mode="json"),
            replay_guardrail=(
                f"Analysis is frozen at {state.timestamp.isoformat()}. Similarity uses only states from sessions "
                "before the replay session; outcome windows are read only for those completed historical matches."
            ),
        )

    def state_at(self, symbol: str, session_date: str, index: int) -> MarketBehavioralState:
        """Build a replay state without retrieving matches or reading outcomes."""

        symbol = symbol.upper()
        session = self._session(symbol, session_date)
        if session.empty:
            raise ValueError(f"no replay data for {symbol} on {session_date}")
        _, state = self._state_from_session(session, index)
        return state

    def watchlist(self, session_date: str, index: int) -> list[dict[str, Any]]:
        items: list[dict[str, Any]] = []
        for symbol in self.config.watchlist:
            session = self._session(symbol, session_date)
            if session.empty:
                items.append({"symbol": symbol, "status": "unavailable"})
                continue
            bounded = max(0, min(int(index), len(session) - 1))
            row = session.iloc[bounded]
            previous = session.iloc[bounded - 1] if bounded > 0 else None
            state = self.state_builder.build(row, previous=previous, source_is_synthetic=self.source_is_synthetic)
            state = self._with_historical_quality(state)
            items.append(
                {
                    "symbol": symbol,
                    "status": "available",
                    "timestamp": state.timestamp.isoformat(),
                    "close": state.price.close,
                    "session_return": state.price.cumulative_session_return,
                    "vwap_relationship": state.price.vwap_relationship,
                    "relative_volume": state.volume.relative_volume,
                    "volume_condition": state.volume.condition,
                    "changes": state.relationship_changes,
                }
            )
        return items

    def _session(self, symbol: str, session_date: str) -> pd.DataFrame:
        bounds = self._session_bounds.get((symbol, session_date))
        if bounds is None:
            return self.features.iloc[0:0]
        return self.features.iloc[bounds[0] : bounds[1]]

    def _state_from_session(
        self,
        session: pd.DataFrame,
        index: int,
    ) -> tuple[int, MarketBehavioralState]:
        bounded_index = max(0, min(int(index), len(session) - 1))
        row = session.iloc[bounded_index]
        previous = session.iloc[bounded_index - 1] if bounded_index > 0 else None
        state = self.state_builder.build(
            row,
            previous=previous,
            source_is_synthetic=self.source_is_synthetic,
        )
        return bounded_index, self._with_historical_quality(state)

    def _with_historical_quality(self, state: MarketBehavioralState) -> MarketBehavioralState:
        if self.historical_data_quality not in {"limited", "rejected"}:
            return state
        issue = (
            "Historical market-data validation is limited; missing sessions or intervals may reduce behavioral-memory support."
            if self.historical_data_quality == "limited"
            else "Historical market-data validation rejected part of the stored evidence."
        )
        return state.model_copy(update={"data_quality_issues": [*state.data_quality_issues, issue]})


def _serialize_match(match: Any, outcome: dict[str, Any]) -> dict[str, Any]:
    ranked = sorted(
        [component for component in match.components if component.score is not None],
        key=lambda component: float(component.score or 0.0),
        reverse=True,
    )
    differences = sorted(
        [component for component in match.components if component.normalized_difference is not None],
        key=lambda component: float(component.normalized_difference or 0.0),
        reverse=True,
    )
    return {
        "reference_id": match.record.record_id,
        "timestamp": match.record.observed_at.isoformat(),
        "session_date": match.record.session_key,
        "similarity": match.similarity,
        "supported_weight": match.supported_weight,
        "status": match.status,
        "strongest_relationships": [component.explanation for component in ranked[:4]],
        "important_differences": [component.explanation for component in differences[:3]],
        "components": [component.model_dump(mode="json") for component in match.components],
        "historical_outcomes": outcome,
        "non_causal_note": "This is a historical observation, not a prediction or trade instruction.",
    }


def _session_bounds(frame: pd.DataFrame) -> dict[tuple[str, str], tuple[int, int]]:
    if frame.empty:
        return {}
    symbols = frame["symbol"].to_numpy(copy=False)
    sessions = frame["session_date"].to_numpy(copy=False)
    changes = np.empty(len(frame), dtype=bool)
    changes[0] = True
    changes[1:] = (symbols[1:] != symbols[:-1]) | (sessions[1:] != sessions[:-1])
    starts = np.flatnonzero(changes)
    ends = np.append(starts[1:], len(frame))
    return {
        (str(symbols[start]), str(sessions[start])): (int(start), int(end))
        for start, end in zip(starts, ends, strict=True)
    }
