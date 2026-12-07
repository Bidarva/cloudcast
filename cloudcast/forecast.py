"""Small, dependency-light helpers shared by training, tests and the API.

Nothing here imports TensorFlow, so it is quick to test.
"""

from __future__ import annotations

import numpy as np

WIN = 288  # 24 hours of 5-minute steps in
HORIZON = 12  # 1 hour of 5-minute steps out


def windows(series: np.ndarray, win: int = WIN, horizon: int = HORIZON):
    """Cut a 1-D series into (input, target) pairs with a sliding window.

    Returns X with shape (n, win, 1) and Y with shape (n, horizon).
    """
    series = np.asarray(series, dtype="float32").ravel()
    n = len(series) - win - horizon + 1
    if n <= 0:
        raise ValueError(f"Series of length {len(series)} is too short for win={win}, horizon={horizon}")
    idx = np.arange(win)[None, :] + np.arange(n)[:, None]
    X = series[idx]
    Y = series[np.arange(horizon)[None, :] + np.arange(win, win + n)[:, None]]
    return X[..., None], Y


LEVEL_STEPS = 12  # the last hour sets the "current level" of a window


def center(X: np.ndarray, steps: int = LEVEL_STEPS):
    """Subtract each window's recent level so the model learns shapes, not levels.

    Returns the centred windows and the level (shape (n, 1)) to add back.
    """
    X = np.asarray(X, dtype="float32")
    level = X[:, -steps:, 0].mean(axis=1, keepdims=True)
    return X - level[:, :, None], level


def rolling_conformal(errors: np.ndarray, start: int, window: int = WIN,
                      coverage: float = 0.90, lag: int = HORIZON) -> np.ndarray:
    """Online conformal radius for each forecast from index `start` onward.

    Forecast i may only use the errors of earlier forecasts whose hour has fully
    passed (index <= i - lag), and only the most recent `window` of them, so the
    band widens or narrows as the workload changes.
    """
    errors = np.asarray(errors, dtype="float64").ravel()
    radii = []
    for i in range(start, len(errors)):
        hi = i - lag + 1
        past = errors[max(0, hi - window):hi]
        radii.append(conformal_radius(past, coverage))
    return np.array(radii)


def time_split(n: int, train: float = 0.70, calib: float = 0.85):
    """Return the end indices of the train and calibration parts (never shuffled)."""
    return int(n * train), int(n * calib)


def naive_forecast(X: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Repeat the last observed value for the whole horizon."""
    return np.repeat(X[:, -1, :], horizon, axis=1)


def seasonal_naive_forecast(X: np.ndarray, horizon: int = HORIZON) -> np.ndarray:
    """Same time yesterday: the first `horizon` values of a 24-hour window."""
    return X[:, :horizon, 0]


def conformal_radius(errors: np.ndarray, coverage: float = 0.90) -> float:
    """Split-conformal radius from calibration errors.

    `errors` holds one score per calibration window (here the largest absolute
    error over the horizon), so the band covers the whole hour at once.
    """
    errors = np.sort(np.asarray(errors, dtype="float64").ravel())
    n = len(errors)
    if n == 0:
        raise ValueError("Need at least one calibration error")
    # the ceil((n + 1) * coverage)-th smallest error (capped at the largest one)
    k = min(n, int(np.ceil((n + 1) * coverage)))
    return float(errors[k - 1])


def metrics(true: np.ndarray, pred: np.ndarray) -> dict:
    err = np.asarray(true) - np.asarray(pred)
    return {"mae": float(np.mean(np.abs(err))), "rmse": float(np.sqrt(np.mean(err**2)))}


def coverage(true: np.ndarray, pred: np.ndarray, radius) -> float:
    """Share of windows where every step of the hour falls inside pred +/- radius.

    `radius` is one number, or one number per window.
    """
    r = np.asarray(radius, dtype="float64").reshape(-1, 1)
    return float(np.mean(np.all(np.abs(np.asarray(true) - np.asarray(pred)) <= r, axis=1)))


def vms_needed(load: float, capacity: float) -> int:
    """VMs needed to serve `load` when one VM handles `capacity` (at least one)."""
    if capacity <= 0:
        raise ValueError("capacity must be positive")
    return max(1, int(np.ceil(load / capacity)))
