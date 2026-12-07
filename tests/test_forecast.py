import numpy as np
import pytest

from cloudcast.forecast import (
    HORIZON,
    WIN,
    center,
    conformal_radius,
    coverage,
    naive_forecast,
    rolling_conformal,
    seasonal_naive_forecast,
    time_split,
    vms_needed,
    windows,
)


def test_windows_shapes_and_alignment():
    s = np.arange(WIN + HORIZON + 4, dtype="float32")
    X, Y = windows(s)
    assert X.shape == (5, WIN, 1) and Y.shape == (5, HORIZON)
    assert X[1, 0, 0] == 1 and Y[1, 0] == WIN + 1  # target starts right after the window


def test_windows_too_short():
    with pytest.raises(ValueError):
        windows(np.zeros(WIN))


def test_time_split_keeps_order():
    assert time_split(100) == (70, 85)


def test_baselines():
    X, _ = windows(np.arange(WIN + HORIZON, dtype="float32"))
    assert np.all(naive_forecast(X) == WIN - 1)
    assert np.array_equal(seasonal_naive_forecast(X)[0], np.arange(HORIZON))


def test_center_removes_recent_level():
    X = np.full((2, WIN, 1), 5.0, dtype="float32")
    Xc, level = center(X)
    assert np.allclose(Xc, 0) and np.allclose(level, 5)


def test_conformal_radius_is_finite_sample_quantile():
    errors = np.arange(1, 11)  # 10 calibration errors
    # ceil(11 * 0.9) / 10 = 1.0 -> the largest error
    assert conformal_radius(errors, 0.90) == 10
    assert conformal_radius(errors, 0.50) == 6


def test_rolling_conformal_only_uses_finished_errors():
    errors = np.array([1.0] * 20 + [100.0] * 5)
    r = rolling_conformal(errors, start=20, window=10, lag=HORIZON)
    assert np.all(r == 1.0)  # the large errors are not known yet


def test_coverage_counts_whole_hours():
    true = np.zeros((2, HORIZON))
    pred = np.zeros((2, HORIZON))
    pred[1, 3] = 2.0
    assert coverage(true, pred, 1.0) == 0.5
    assert coverage(true, pred, [1.0, 3.0]) == 1.0


def test_vms_needed():
    assert vms_needed(41, 10) == 5
    assert vms_needed(0, 10) == 1
    with pytest.raises(ValueError):
        vms_needed(5, 0)
