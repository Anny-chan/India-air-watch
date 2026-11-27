import numpy as np
import pandas as pd
import pytest

from airwatch import metrics as m


def test_basic_errors():
    y, p = np.array([10.0, 20.0, 30.0]), np.array([12.0, 18.0, 36.0])
    assert m.mae(y, p) == pytest.approx(10 / 3)
    assert m.rmse(y, p) == pytest.approx(np.sqrt((4 + 4 + 36) / 3))
    assert m.bias(y, p) == pytest.approx(2.0)  # (+2 - 2 + 6) / 3: forecasts run high


def test_skill_is_the_share_of_the_reference_error_removed():
    assert m.skill(6.0, 10.0) == pytest.approx(0.4)
    assert m.skill(10.0, 10.0) == 0.0
    assert m.skill(15.0, 10.0) == pytest.approx(-0.5)  # worse than the reference
    assert np.isnan(m.skill(1.0, 0.0))


def test_interval_stats():
    out = m.interval_stats([1, 5, 9, 20], [0, 0, 0, 0], [10, 10, 10, 10])
    assert out == {"coverage": 0.75, "mean_width": 10.0}


def test_alert_scores_from_a_known_confusion_matrix():
    y = np.array([100, 100, 100, 100, 20, 20, 20, 20, 20, 20.0])
    p = np.array([100, 100, 100, 20, 100, 20, 20, 20, 20, 20.0])  # 3 hits, 1 miss, 1 false alarm
    out = m.alert_stats(y, p, 60)
    assert (out["tp"], out["fp"], out["fn"], out["tn"]) == (3, 1, 1, 5)
    assert out["precision"] == pytest.approx(0.75) and out["recall"] == pytest.approx(0.75)
    assert out["f1"] == pytest.approx(0.75)


def test_alert_scores_without_any_event_are_undefined_not_zero():
    out = m.alert_stats([10, 20], [10, 20], 60)
    assert np.isnan(out["precision"]) and np.isnan(out["recall"]) and np.isnan(out["f1"])


def test_band_accuracy_counts_exact_and_one_off():
    y = [20, 45, 75, 100, 200, 300]  # Good, Satisfactory, Moderate, Poor, Very Poor, Severe
    p = [25, 70, 75, 140, 300, 300]  # same, +1, same, +1 (Very Poor), +1, same
    out = m.band_stats(y, p)
    assert out["exact"] == pytest.approx(3 / 6) and out["within_one"] == pytest.approx(1.0)


def test_bootstrap_interval_is_reproducible_and_brackets_the_estimate():
    rng = np.random.default_rng(0)
    a = np.abs(rng.normal(8, 2, 400))
    b = np.abs(rng.normal(10, 2, 400))
    stat = lambda x, y: 1 - x.mean(axis=1) / y.mean(axis=1)  # noqa: E731
    low, high = m.block_bootstrap_ci(a, b, stat, block=7, samples=500, seed=1)
    again = m.block_bootstrap_ci(a, b, stat, block=7, samples=500, seed=1)
    assert (low, high) == again
    point = 1 - a.mean() / b.mean()
    assert low < point < high and high - low < 0.15


def test_bootstrap_interval_is_wider_when_neighbouring_days_are_alike():
    # Errors that come in long runs carry less information than independent ones.
    rng = np.random.default_rng(0)
    independent = np.abs(rng.normal(10, 3, 600))
    runs = np.repeat(np.abs(rng.normal(10, 3, 60)), 10)
    ref = np.full(600, 10.0)
    stat = lambda x, y: 1 - x.mean(axis=1) / y.mean(axis=1)  # noqa: E731
    low_i, high_i = m.block_bootstrap_ci(independent, ref, stat, block=10, samples=800, seed=2)
    low_r, high_r = m.block_bootstrap_ci(runs, ref, stat, block=10, samples=800, seed=2)
    assert (high_r - low_r) > 1.5 * (high_i - low_i)


def test_bootstrap_copes_with_tiny_samples():
    stat = lambda x, y: x.mean(axis=1) - y.mean(axis=1)  # noqa: E731
    assert np.isnan(m.block_bootstrap_ci([1.0], [2.0], stat, block=7, samples=10)[0])
    low, high = m.block_bootstrap_ci([1.0, 2.0, 3.0], [2.0, 3.0, 4.0], stat, block=7, samples=50)
    assert low == pytest.approx(-1.0) and high == pytest.approx(-1.0)


def test_results_are_made_safe_for_json():
    out = m.jsonable(
        {
            "a": np.float64(1.23456789),
            "b": float("nan"),
            "c": [np.int64(3), float("inf")],
            5: np.bool_(True),
        }
    )
    assert out == {"a": 1.2346, "b": None, "c": [3, None], "5": True}


def predictions(n=120, seed=0):
    rng = np.random.default_rng(seed)
    y = np.exp(4 + 0.4 * rng.standard_normal(n))
    good = y * np.exp(0.1 * rng.standard_normal(n))
    persistence = np.roll(y, 1)
    return pd.DataFrame(
        {
            "target_date": pd.date_range("2025-01-01", periods=n),
            "y": y,
            "persistence": persistence,
            "climatology": np.full(n, np.exp(4)),
            "ridge": good * 1.1,
            "gbm_p10": good * 0.8,
            "gbm_p50": good,
            "gbm_p90": good * 1.25,
            "gbm_cal_low": good * 0.75,
            "gbm_cal_high": good * 1.3,
            "nowx_p50": good * np.exp(0.2 * rng.standard_normal(n)),
        }
    )


def test_the_evaluation_has_every_headline_number():
    out = m.evaluate_predictions(
        predictions(), thresholds=(60.0, 90.0), alpha=0.2, block=7, samples=200
    )
    assert out["n"] == 120
    assert set(out["models"]) == {"persistence", "climatology", "ridge", "gbm", "gbm_noweather"}
    assert out["models"]["gbm"]["mae"] < out["models"]["persistence"]["mae"]
    skill = out["skill_vs_persistence"]["gbm"]
    assert skill["ci_low"] < skill["value"] < skill["ci_high"] and skill["value"] > 0.3
    assert out["weather_gain"]["mae_reduction"] > 0
    assert out["interval"]["nominal"] == pytest.approx(0.8)
    assert out["interval"]["coverage_calibrated"] >= out["interval"]["coverage_raw"]
    assert set(out["alerts"]) == {"60", "90"}
    assert out["alerts"]["60"]["n_positive"] == int((predictions()["y"] > 60).sum())
    assert set(out["bands"]) == {"persistence", "gbm"}
    import json

    json.dumps(m.jsonable(out))  # must serialise


def test_rows_with_missing_predictions_are_left_out_for_every_model():
    data = predictions()
    data.loc[:9, "ridge"] = np.nan
    out = m.evaluate_predictions(data, thresholds=(60.0,), alpha=0.2, block=7, samples=50)
    assert out["n"] == 110
    assert m.evaluate_predictions(
        data.iloc[0:0], thresholds=(60.0,), alpha=0.2, block=7, samples=50
    ) == {"n": 0}
