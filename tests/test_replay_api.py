import pandas as pd
from fastapi.testclient import TestClient

from neraium_trading.api import create_app


def test_replay_advances_chronologically_without_future_memory(demo_service) -> None:
    replay = demo_service.replay_engine()
    date = replay.dates("NVDA")[-1]
    first = replay.snapshot("NVDA", date, 30)
    later = replay.snapshot("NVDA", date, 31)
    assert later.timestamp - first.timestamp == pd.Timedelta(minutes=1)
    assert later.index == first.index + 1
    assert all(pd.Timestamp(match["timestamp"]).date() < pd.Timestamp(date).date() for match in later.historical_matches)
    assert pd.Timestamp(later.evidence_package["provenance"]["replay_as_of"]) == pd.Timestamp(later.timestamp)


def test_api_dashboard_replay_and_persistence(demo_service) -> None:
    app = create_app(demo_service, bootstrap_on_startup=False)
    with TestClient(app) as client:
        assert client.get("/").status_code == 200
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["execution_enabled"] is False
        dates = client.get("/api/replay/dates", params={"symbol": "NVDA"}).json()["dates"]
        response = client.get(
            "/api/replay/snapshot",
            params={"symbol": "NVDA", "session_date": dates[-1], "index": 75},
        )
        assert response.status_code == 200
        snapshot = response.json()
        assert snapshot["historical_matches"]
        persisted = client.post(
            "/api/evidence/packages",
            json={"symbol": "NVDA", "session_date": dates[-1], "index": 75},
        )
        assert persisted.status_code == 201
        package_id = persisted.json()["id"]
        assert client.get(f"/api/evidence/packages/{package_id}").status_code == 200


def test_evaluation_reports_retrieval_quality_not_profit(demo_service) -> None:
    replay = demo_service.replay_engine()
    date = replay.dates("NVDA")[-1]
    result = demo_service.evaluator().evaluate("NVDA", date, step=120)
    assert result["sampled_timestamps"] == 4
    assert "profit" not in result
    assert "profitability claim" in result["non_objective"]
    assert "mean_match_stability" in result
