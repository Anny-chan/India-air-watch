import numpy as np
import pandas as pd
import pytest

from airwatch import calibration as c


def test_scores_are_negative_inside_the_range_and_positive_outside():
    y = np.array([50.0, 10.0, 200.0])
    low, high = np.array([40.0, 40.0, 40.0]), np.array([100.0, 100.0, 100.0])
    scores = c.conformity_scores(y, low, high)
    assert scores[0] < 0 and scores[1] > 0 and scores[2] > 0
    assert scores[1] == pytest.approx(np.log1p(40) - np.log1p(10))
    assert scores[2] == pytest.approx(np.log1p(200) - np.log1p(100))


def test_the_offset_is_the_right_order_statistic():
    scores = np.arange(1, 101, dtype=float)  # 100 scores
    assert c.conformal_offset(scores, alpha=0.2) == 81.0  # ceil(101 * 0.8) = 81st smallest
    assert c.conformal_offset(scores, alpha=0.1) == 91.0


def test_too_few_outcomes_give_no_offset_and_nan_is_ignored():
    assert c.conformal_offset(np.ones(10), 0.2) is None
    assert c.conformal_offset(np.r_[np.full(40, np.nan), np.ones(10)], 0.2) is None
    assert c.conformal_offset(np.r_[np.full(5, np.nan), np.arange(40.0)], 0.2) is not None


def test_widening_is_multiplicative_and_keeps_the_median_inside():
    low, high = c.widen([40.0], [60.0], [100.0], 0.2)
    assert low[0] < 40 and high[0] > 100
    assert low[0] == pytest.approx(np.expm1(np.log1p(40) - 0.2))
    narrow_low, narrow_high = c.widen([40.0], [60.0], [100.0], -5.0)
    assert narrow_low[0] <= 60 <= narrow_high[0]  # a huge narrowing cannot cross the median
    same = c.widen([40.0], [60.0], [100.0], None)
    assert same[0][0] == 40.0 and same[1][0] == 100.0
    assert c.widen([1.0], [2.0], [3.0], 50.0)[0][0] == 0.0  # never below zero


def make_frame(n=400, seed=0, spread=0.3):
    rng = np.random.default_rng(seed)
    issue = pd.date_range("2025-01-01", periods=n, freq="D")
    truth = np.exp(4 + 0.5 * rng.standard_normal(n))
    median = np.full(n, np.exp(4))
    sigma = 0.5 * spread  # the stated range is too narrow when spread < 0.6
    return pd.DataFrame(
        {
            "issue_date": issue,
            "target_date": issue,  # lead 0
            "y": truth,
            "low": np.exp(4 - 1.2816 * sigma),
            "median": median,
            "high": np.exp(4 + 1.2816 * sigma),
        }
    )


def test_an_overconfident_range_is_widened_until_it_covers_about_80_percent():
    frame = make_frame()
    raw = ((frame["y"] >= frame["low"]) & (frame["y"] <= frame["high"])).mean()
    low, high = c.online_calibrated_range(frame, alpha=0.2, window=180)
    late = slice(100, None)
    calibrated = ((frame["y"] >= low) & (frame["y"] <= high))[late].mean()
    assert raw < 0.5
    assert 0.72 <= calibrated <= 0.88


def test_the_early_days_without_history_keep_the_raw_range():
    frame = make_frame(n=50)
    low, high = c.online_calibrated_range(frame, alpha=0.2, window=180)
    assert (low[:20] == frame["low"].to_numpy()[:20]).all()


@pytest.mark.leakage
def test_the_calibration_never_peeks_at_outcomes_that_were_not_known_yet():
    frame = make_frame(n=200)
    low, high = c.online_calibrated_range(frame, alpha=0.2, window=180)
    changed = frame.copy()
    changed.loc[150:, "y"] = 1e6  # outcomes from day 150 on become absurd
    low2, high2 = c.online_calibrated_range(changed, alpha=0.2, window=180)
    assert np.array_equal(low[:151], low2[:151]) and np.array_equal(high[:151], high2[:151])
    assert not np.array_equal(high[170:], high2[170:])  # but it does react once they are known
