import pandas as pd
import pytest

from neraium_trading.cli import _execute, parser
from neraium_trading.evaluation import RANDOM_BASELINE_SEED, RETRIEVED_NEIGHBORHOOD_SIZE
from neraium_trading.outcomes import OUTCOME_COMPARISON_METRICS, OUTCOME_HORIZONS


def test_diagnostic_excludes_current_and_future_sessions_and_shares_candidate_universe(
    demo_service,
) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-2]
    session_start = pd.Timestamp(
        replay._session("NVDA", session_date).iloc[0]["timestamp"]
    )

    stored = replay.memory.repository.frame
    stored_symbol = stored[stored["symbol"] == "NVDA"]
    assert (stored_symbol["session_date"] == session_date).any()
    assert (stored_symbol["session_date"] > session_date).any()

    result = demo_service.evaluator().evaluate("NVDA", session_date, step=120)
    for observation in result["observations"]:
        state = replay.state_at("NVDA", session_date, observation["sample_index"])
        eligible_ids = {
            record.record_id
            for record in replay.memory.repository.candidates_for(state)
        }
        retrieved_ids = {
            match["reference_id"] for match in observation["retrieved_neighborhood"]
        }
        random_ids = {
            match["reference_id"] for match in observation["random_baseline"]
        }
        controls = observation["outcome_control"]
        control_ids = {
            match["control_reference_id"]
            for match in controls
            if match["control_reference_id"] is not None
        }

        assert observation["candidate_pool_size"] == len(eligible_ids)
        assert retrieved_ids <= eligible_ids
        assert random_ids <= eligible_ids
        assert control_ids <= eligible_ids
        assert len(random_ids) == min(RETRIEVED_NEIGHBORHOOD_SIZE, len(eligible_ids))
        for horizon in OUTCOME_HORIZONS:
            outcome = observation["outcome_discrimination"]["horizons"][horizon]
            assert outcome["retrieved"]["requested_count"] == len(retrieved_ids)
            assert outcome["outcome_control"]["requested_count"] == len(retrieved_ids)
            assert outcome["paired_comparable_count"] <= min(
                outcome["retrieved_available_count"],
                outcome["control_available_count"],
            )
        for match in [
            *observation["retrieved_neighborhood"],
            *observation["random_baseline"],
        ]:
            assert match["symbol"] == "NVDA"
            assert match["session_date"] != session_date
            assert pd.Timestamp(match["timestamp"]) < session_start
        for control in controls:
            assert control["matching_method"] in {
                "exact_minutes_since_open",
                "widened_minutes_since_open",
                "unmatched_after_deterministic_widening",
            }
            assert "candidate_pool_size" in control
            if control["control_reference_id"] is not None:
                assert control["control_session_date"] != session_date
                assert pd.Timestamp(control["control_timestamp"]) < session_start
                assert abs(control["minutes_since_open_difference"]) <= control[
                    "tolerance_minutes"
                ]
                assert control["tolerance_minutes"] <= 15

        matching = observation["outcome_control_matching"]
        assert matching["matched_count"] + matching["unmatched_count"] == matching[
            "requested_count"
        ]
        assert matching["requested_count"] == len(retrieved_ids)


def test_diagnostic_is_deterministic_and_records_the_production_top_18(demo_service) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    evaluator = demo_service.evaluator()

    first = evaluator.evaluate("NVDA", session_date, step=120)
    second = evaluator.evaluate("NVDA", session_date, step=120)

    assert first["random_seed"] == RANDOM_BASELINE_SEED
    assert [item["random_baseline"] for item in first["observations"]] == [
        item["random_baseline"] for item in second["observations"]
    ]
    assert [item["outcome_control"] for item in first["observations"]] == [
        item["outcome_control"] for item in second["observations"]
    ]
    assert [item["outcome_discrimination"] for item in first["observations"]] == [
        item["outcome_discrimination"] for item in second["observations"]
    ]
    for observation in first["observations"]:
        state = replay.state_at("NVDA", session_date, observation["sample_index"])
        production = replay.memory.retrieve(state, limit=RETRIEVED_NEIGHBORHOOD_SIZE)
        assert [
            (item["reference_id"], item["similarity"])
            for item in observation["retrieved_neighborhood"]
        ] == [
            (match.record.record_id, match.similarity) for match in production.matches
        ]
        assert observation["candidate_similarity_distribution"]["scope"] == (
            "full_eligible_candidate_pool"
        )
        assert observation["candidate_similarity_distribution"]["eligible_count"] == (
            observation["candidate_pool_size"]
        )
        if observation["retrieved_mean_similarity"] is not None:
            assert 0 <= observation["retrieved_mean_similarity_percentile_rank"] <= 100
            assert 0 <= observation["strongest_retrieved_similarity_percentile_rank"] <= 100
        if observation["random_baseline_mean_similarity"] is not None:
            expected_absolute = (
                observation["retrieved_mean_similarity"]
                - observation["random_baseline_mean_similarity"]
            )
            assert observation["retrieved_mean_absolute_lift"] == pytest.approx(expected_absolute)
            assert observation["retrieved_mean_relative_lift"] == pytest.approx(
                expected_absolute / observation["random_baseline_mean_similarity"]
            )

    summary = first["session_summary"]
    assert summary["averages"]["retrieved_mean_similarity"] == (
        summary["distributions"]["retrieved_mean_similarity"]["mean"]
    )
    assert set(summary["outcome_discrimination"]["horizons"]) == set(OUTCOME_HORIZONS)
    for horizon in OUTCOME_HORIZONS:
        comparison = summary["outcome_discrimination"]["horizons"][horizon]
        assert set(OUTCOME_COMPARISON_METRICS) <= set(comparison["differences"])
    assert "profit" not in first
    assert "non-predictive" in first["non_objective"]


def test_outcomes_are_not_inputs_to_retrieval_or_random_selection(demo_service) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    evaluator = demo_service.evaluator()
    original_outcomes = replay.outcomes

    before = evaluator.evaluate("NVDA", session_date, step=120)

    class ExtremeOutcomes:
        @staticmethod
        def for_match(match) -> dict:
            return {
                "status": "observed",
                "windows": {
                    horizon: {
                        "available": True,
                        "forward_return": 0.5,
                        "maximum_favorable_movement": 0.75,
                        "maximum_adverse_movement": -0.25,
                    }
                    for horizon in OUTCOME_HORIZONS
                },
            }

    try:
        replay.outcomes = ExtremeOutcomes()
        after = evaluator.evaluate("NVDA", session_date, step=120)
    finally:
        replay.outcomes = original_outcomes

    def selection_signature(
        report: dict,
    ) -> list[tuple]:
        return [
            (
                [
                    (match["reference_id"], match["similarity"])
                    for match in observation["retrieved_neighborhood"]
                ],
                [
                    (match["reference_id"], match["similarity"])
                    for match in observation["random_baseline"]
                ],
                [match["reference_id"] for match in observation["random_baseline"]],
                [match["control_reference_id"] for match in observation["outcome_control"]],
            )
            for observation in report["observations"]
        ]

    assert selection_signature(after) == selection_signature(before)
    scored = next(
        observation
        for observation in after["observations"]
        if observation["retrieved_neighborhood"]
    )
    assert scored["outcome_discrimination"]["horizons"]["5m"]["retrieved"][
        "median_forward_return"
    ] == 0.5


def test_late_session_controls_remove_horizon_availability_imbalance(
    demo_service,
) -> None:
    replay = demo_service.replay_engine()
    session_date = replay.dates("NVDA")[-1]
    result = demo_service.evaluator().evaluate("NVDA", session_date, step=120)
    late = next(
        observation for observation in result["observations"] if observation["sample_index"] == 360
    )
    for horizon in ("30m", "60m"):
        comparison = late["outcome_discrimination"]["horizons"][horizon]
        assert comparison["retrieved_available_count"] == comparison[
            "control_available_count"
        ]
        assert comparison["paired_comparable_count"] == comparison[
            "retrieved_available_count"
        ]
        assert comparison["excluded_count"] + comparison["paired_comparable_count"] == late[
            "match_count"
        ]
        assert comparison["retrieved"]["observation_count"] == comparison[
            "outcome_control"
        ]["observation_count"]

    matched_controls = [
        control
        for control in late["outcome_control"]
        if control["control_reference_id"] is not None
    ]
    assert matched_controls
    assert all(abs(control["minutes_since_open_difference"]) <= 5 for control in matched_controls)
    assert late["outcome_control_matching"]["unmatched_count"] == 0


@pytest.mark.parametrize("step", [5, 15, 30])
def test_evaluate_cli_runs_diagnostics_at_supported_sampling_steps(
    demo_service,
    step: int,
) -> None:
    session_date = demo_service.replay_engine().dates("NVDA")[-1]
    args = parser().parse_args(
        ["evaluate", "NVDA", session_date, "--step", str(step)]
    )
    assert args.command == "evaluate"
    assert args.step == step
    result = _execute(args, demo_service)
    assert result is not None
    assert result["sample_step_minutes"] == step
    assert result["observations"]
    assert "retrieved_mean_absolute_lift" in result["observations"][0]
    outcome = result["observations"][0]["outcome_discrimination"]
    assert set(outcome["horizons"]) == set(OUTCOME_HORIZONS)
    assert "outcome_discrimination" in result["session_summary"]
