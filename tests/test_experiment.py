import numpy as np
import pandas as pd
import pytest

from tankroute import experiment


def test_the_budget_grows_with_the_problem(real):
    """A budget generous for five tanks says nothing about fifty."""
    from dataclasses import replace

    small = experiment.budget(real)
    large = experiment.budget(
        replace(
            real,
            demand=np.ones(80),
            start_level=np.ones(80),
            max_level=np.ones(80) * 10,
            min_level=np.zeros(80),
            holding=np.ones(80) * 0.1,
            coords=np.zeros((81, 2)),
        )
    )
    assert small == 5.0
    assert large > small


def test_the_subset_is_chosen_by_position_not_by_result():
    """Always the first replicate at each size, so it cannot flatter a method."""
    chosen = experiment.subset()
    if not chosen:
        pytest.skip("benchmark not fetched; run `tankroute fetch`")
    assert all(name.startswith("abs1n") for _, name in chosen)
    assert len(set(chosen)) == len(chosen)
    assert {family for family, _ in chosen} == set(
        __import__("tankroute.instances", fromlist=["FAMILIES"]).FAMILIES
    )


def _frame(better: str, margin: float, noise: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for index in range(20):
        base = 10.0 + index
        for method in ("greedy", "anneal", "hyper"):
            gap = base + (0.0 if method == better else margin)
            for seed in (0, 1):
                rows.append(
                    {
                        "family": "synthetic",
                        "instance": f"i{index}",
                        "fleet": 2,
                        "method": method,
                        "seed": seed,
                        "gap": gap + rng.normal(0, noise),
                        "customers": 10,
                    }
                )
    return pd.DataFrame(rows)


def test_a_clear_winner_is_found_and_called_significant():
    summary = experiment.compare(_frame("hyper", margin=5.0))
    assert summary["wins"]["hyper"] == 20
    assert summary["friedman"]["methods_differ"]
    pair = next(
        p for p in summary["pairwise"] if {p["a"], p["b"]} == {"hyper", "anneal"}
    )
    assert pair["significant"]
    assert pair["lower_gap"] == "hyper"
    assert abs(pair["median_difference"]) == pytest.approx(5.0)


def test_methods_that_tie_are_not_declared_different():
    """The whole point of the test: a prettier mean is not a result.

    When every method scores identically the Friedman statistic is undefined,
    which must be read as a tie rather than crash or leak a NaN into the report.
    """
    summary = experiment.compare(_frame("hyper", margin=0.0))
    assert summary["friedman"]["p_value"] == 1.0
    assert not summary["friedman"]["methods_differ"]
    assert all(not pair["significant"] for pair in summary["pairwise"])
    assert all(pair["lower_gap"] is None for pair in summary["pairwise"])


def test_holm_correction_only_ever_raises_a_p_value():
    summary = experiment.compare(_frame("hyper", margin=1.0, noise=0.5))
    for pair in summary["pairwise"]:
        assert pair["holm_p_value"] >= pair["p_value"] - 1e-12
        assert pair["holm_p_value"] <= 1.0


def test_holm_p_values_do_not_decrease_down_the_ranking():
    summary = experiment.compare(_frame("hyper", margin=2.0, noise=1.0))
    ordered = sorted(summary["pairwise"], key=lambda pair: pair["p_value"])
    adjusted = [pair["holm_p_value"] for pair in ordered]
    assert adjusted == sorted(adjusted)


def test_seeds_are_averaged_before_the_tests_see_them():
    """Otherwise repeats of one instance would count as independent evidence."""
    summary = experiment.compare(_frame("hyper", margin=3.0))
    assert summary["instances_paired"] == 20


def test_matching_a_published_value_is_counted_separately():
    frame = _frame("hyper", margin=4.0)
    frame.loc[frame["method"] == "hyper", "gap"] = 0.0
    summary = experiment.compare(frame)
    assert summary["matched_or_beat_published"]["hyper"] == 20
    assert summary["matched_or_beat_published"]["greedy"] == 0


def _reliability_frame() -> pd.DataFrame:
    rows = []
    for safety, planned, realised, stockout in (
        (0.0, 100.0, 300.0, 0.25),
        (0.5, 150.0, 170.0, 0.02),
        (1.0, 190.0, 195.0, 0.00),
    ):
        for spread in (0.0, 0.25):
            rows.append(
                {
                    "family": "synthetic",
                    "instance": "i0",
                    "customers": 10,
                    "safety_periods": safety,
                    "spread": spread,
                    "seed": 0,
                    "feasible": True,
                    "planned_cost": planned,
                    "realised_cost": planned if spread == 0 else realised,
                    "stockout_rate": 0.0 if spread == 0 else stockout,
                    "short_drop_rate": 0.0,
                    "returned_volume": 0.0,
                    "emergency_distance": 0.0,
                }
            )
    return pd.DataFrame(rows)


def test_the_control_run_is_kept_out_of_the_trade_off_curve():
    """Spread zero reproduces the benchmark and is the control, not evidence."""
    summary = experiment.reliability_summary(_reliability_frame())
    baseline = summary["benchmark_plan"]
    assert baseline["realised_cost"] == 300.0
    assert summary["deterministic_cost"]["0.0"] == 100.0


def test_the_cheapest_plan_in_practice_is_reported_with_its_paper_cost():
    summary = experiment.reliability_summary(_reliability_frame())
    best = summary["best_in_practice"]
    assert best["safety_periods"] == 0.5
    assert summary["paper_cost_increase_pct"] == pytest.approx(50.0)
    assert summary["real_cost_change_pct"] < 0


def test_credit_summary_names_the_most_used_move_per_method():
    frame = pd.DataFrame(
        [
            {"method": "hyper", "heuristic": "ruin_customer", "share": 0.6, "credit": 1.0},
            {"method": "hyper", "heuristic": "two_opt", "share": 0.1, "credit": 0.2},
            {"method": "anneal", "heuristic": "ruin_customer", "share": 0.2, "credit": float("nan")},
            {"method": "anneal", "heuristic": "two_opt", "share": 0.3, "credit": float("nan")},
        ]
    )
    summary = experiment.credit_summary(frame)
    assert summary["most_used"]["hyper"] == "ruin_customer"
    assert summary["most_used"]["anneal"] == "two_opt"
    assert summary["spread_of_reliance"]["hyper"] > summary["spread_of_reliance"]["anneal"]
    assert set(summary["accepted_share"]) == {"hyper", "anneal"}


def test_two_methods_are_compared_without_a_friedman_test():
    """Friedman needs three groups; with two, the paired test is the whole story.

    Reported as not applicable rather than as a placeholder p-value, which would
    read as a result that was never computed.
    """
    frame = _frame("hyper", margin=4.0)
    frame = frame[frame["method"] != "greedy"]
    summary = experiment.compare(frame)
    assert summary["friedman"]["p_value"] is None
    assert summary["friedman"]["methods_differ"] is None
    assert "not applicable" in summary["friedman"]["note"]
    assert len(summary["pairwise"]) == 1
    assert summary["pairwise"][0]["significant"]
    assert summary["pairwise"][0]["lower_gap"] == "hyper"
