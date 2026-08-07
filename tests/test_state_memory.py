import pandas as pd

from neraium_trading.state import MarketStateBuilder


def test_behavioral_state_is_structured_and_not_a_single_score(demo_service) -> None:
    features = demo_service.store.read_features(symbols=["NVDA"])
    last_date = sorted(features["session_date"].unique())[-1]
    session = features[features["session_date"] == last_date].reset_index(drop=True)
    state = MarketStateBuilder().build(session.iloc[75], previous=session.iloc[74], source_is_synthetic=True)
    assert state.symbol == "NVDA"
    assert state.price.vwap_relationship in {"above", "below"}
    assert state.volume.condition in {"elevated", "typical", "light", "unknown"}
    assert state.relative_strength.qqq_relative_performance is not None
    assert state.persistence.description
    assert "score" not in state.model_dump()


def test_similarity_uses_only_prior_sessions_and_exposes_components(demo_service) -> None:
    replay = demo_service.replay_engine()
    date = replay.dates("NVDA")[-1]
    snapshot = replay.snapshot("NVDA", date, 75)
    assert snapshot.historical_matches
    session_start = pd.Timestamp(f"{date} 09:30", tz="America/New_York").tz_convert("UTC")
    assert all(pd.Timestamp(match["timestamp"]) < session_start for match in snapshot.historical_matches)
    assert len({match["session_date"] for match in snapshot.historical_matches}) == len(snapshot.historical_matches)
    assert all(match["components"] for match in snapshot.historical_matches)
    assert all(match["supported_weight"] >= 0.68 for match in snapshot.historical_matches)

