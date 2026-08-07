from __future__ import annotations

from typing import Any

import numpy as np

from .replay import HistoricalReplayEngine


class RetrievalEvaluator:
    """Evaluate recognition quality without optimizing for trading profit."""

    def __init__(self, replay: HistoricalReplayEngine) -> None:
        self.replay = replay

    def evaluate(self, symbol: str, session_date: str, *, step: int = 15) -> dict[str, Any]:
        session = self.replay._session(symbol.upper(), session_date)
        if session.empty:
            raise ValueError(f"no replay data for {symbol} on {session_date}")
        observations: list[dict[str, Any]] = []
        previous_ids: set[str] | None = None
        for index in range(0, len(session), max(1, step)):
            snapshot = self.replay.snapshot(symbol, session_date, index)
            ids = {str(match["reference_id"]) for match in snapshot.historical_matches}
            similarities = [float(match["similarity"]) for match in snapshot.historical_matches]
            stability = None
            if previous_ids is not None:
                union = ids | previous_ids
                stability = len(ids & previous_ids) / len(union) if union else 1.0
            observations.append(
                {
                    "timestamp": snapshot.timestamp.isoformat(),
                    "match_count": len(ids),
                    "mean_similarity": float(np.mean(similarities)) if similarities else None,
                    "strongest_similarity": max(similarities) if similarities else None,
                    "match_stability": stability,
                    "weak_match_count": sum(value < 0.45 for value in similarities),
                    "insufficient_evidence": not ids,
                }
            )
            previous_ids = ids
        counts = [item["match_count"] for item in observations]
        strengths = [item["mean_similarity"] for item in observations if item["mean_similarity"] is not None]
        stability = [item["match_stability"] for item in observations if item["match_stability"] is not None]
        return {
            "symbol": symbol.upper(),
            "session_date": session_date,
            "evaluation_method": "chronological_retrieval-diagnostics-v1",
            "sampled_timestamps": len(observations),
            "mean_comparable_states": float(np.mean(counts)) if counts else 0.0,
            "mean_similarity_strength": float(np.mean(strengths)) if strengths else None,
            "mean_match_stability": float(np.mean(stability)) if stability else None,
            "weak_match_count": sum(item["weak_match_count"] for item in observations),
            "insufficient_evidence_count": sum(item["insufficient_evidence"] for item in observations),
            "observations": observations,
            "non_objective": "This evaluates retrieval behavior, not profitability or forecast accuracy.",
        }

