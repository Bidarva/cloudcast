"""Train the CloudCast LSTM, add a conformal 90% range and compare with baselines.

Run from the project root:
    python scripts/get_data.py
    python src/train.py
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudcast.forecast import (  # noqa: E402
    HORIZON,
    WIN,
    center,
    conformal_radius,
    coverage,
    metrics,
    naive_forecast,
    rolling_conformal,
    seasonal_naive_forecast,
    time_split,
    windows,
)

SEED = 42
COVERAGE = 0.90
DATA = Path("data/cpu_5min.csv")
MODELS = Path("models")


def build_model():
    from tensorflow import keras

    model = keras.Sequential(
        [
            keras.layers.Input((WIN, 1)),
            keras.layers.LSTM(64),
            keras.layers.Dense(HORIZON),
        ]
    )
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="mae")
    return model


def main() -> None:
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)

    df = pd.read_csv(DATA, parse_dates=["timestamp"]).set_index("timestamp")
    y = df["cpu"].to_numpy(dtype="float32").reshape(-1, 1)
    n = len(y)
    tr, ca = time_split(n)

    scaler = MinMaxScaler().fit(y[:tr])  # fit on the training part only
    s = scaler.transform(y).ravel()

    # Calibration and test windows each predict hours that start inside their own part
    Xtr, Ytr = windows(s[:tr])
    Xca, Yca = windows(s[tr - WIN : ca])
    Xte, Yte = windows(s[ca - WIN :])
    print(f"Windows: train={len(Xtr)} calibration={len(Xca)} test={len(Xte)}")

    # The model sees each window minus its last-hour level and predicts the change
    Xtr_c, lvl_tr = center(Xtr)
    model = build_model()
    model.fit(
        Xtr_c,
        Ytr - lvl_tr,
        validation_split=0.1,
        epochs=60,
        batch_size=64,
        verbose=2,
        callbacks=[keras.callbacks.EarlyStopping(patience=8, restore_best_weights=True)],
    )

    def inv(a: np.ndarray) -> np.ndarray:
        return scaler.inverse_transform(a.reshape(-1, 1)).reshape(a.shape)

    def forecast(X: np.ndarray) -> np.ndarray:
        Xc, lvl = center(X)
        return inv(model.predict(Xc, verbose=0) + lvl)

    periods = {
        "calibration": (inv(Yca), forecast(Xca), Xca),
        "test": (inv(Yte), forecast(Xte), Xte),
    }

    # One error score per forecast: the largest miss over its hour
    err = {k: np.abs(t - p).max(axis=1) for k, (t, p, _) in periods.items()}
    q_static = conformal_radius(err["calibration"], COVERAGE)

    # Online conformal on the test part: each forecast uses only the last 24 h of finished errors
    seq = np.concatenate([err["calibration"], err["test"]])
    q_roll = rolling_conformal(seq, start=len(err["calibration"]), coverage=COVERAGE)
    q_now = conformal_radius(seq[-WIN:], COVERAGE)  # radius for live use, from the latest day

    results = {}
    for period, (true, pred, X) in periods.items():
        results[period] = {
            "Naive": metrics(true, inv(naive_forecast(X))),
            "Seasonal naive": metrics(true, inv(seasonal_naive_forecast(X))),
            "LSTM": metrics(true, pred),
        }
    true_te, pred_te, _ = periods["test"]
    intervals = {
        "static": {"radius": q_static, "coverage": coverage(true_te, pred_te, q_static)},
        "rolling": {"mean_radius": float(q_roll.mean()), "coverage": coverage(true_te, pred_te, q_roll)},
    }

    for period, rows in results.items():
        print(f"\n{period}")
        for name, m in rows.items():
            print(f"  {name:15s} MAE={m['mae']:.3f}  RMSE={m['rmse']:.3f}")
    print(f"\nStatic conformal:  +/-{q_static:.2f}  test coverage={intervals['static']['coverage']:.3f}")
    print(f"Rolling conformal: +/-{q_roll.mean():.2f} on average  test coverage={intervals['rolling']['coverage']:.3f}")
    print(f"Live radius (last 24 h): +/-{q_now:.2f}")

    MODELS.mkdir(exist_ok=True)
    model.save(MODELS / "lstm.keras")
    joblib.dump(
        {"scaler": scaler, "q": q_now, "win": WIN, "horizon": HORIZON, "coverage": COVERAGE},
        MODELS / "meta.joblib",
    )
    summary = {
        "data": "NAB realAWSCloudwatch/ec2_cpu_utilization_5f5533 (5-minute CPU %, 14 days)",
        "rows": n,
        "windows": {"train": len(Xtr), "calibration": len(Xca), "test": len(Xte)},
        "periods": {
            "calibration": [str(df.index[tr]), str(df.index[ca - 1])],
            "test": [str(df.index[ca]), str(df.index[-1])],
        },
        "results": results,
        "intervals": intervals,
        "live_radius": q_now,
        "target_coverage": COVERAGE,
    }
    (MODELS / "metrics.json").write_text(json.dumps(summary, indent=2))
    np.save(MODELS / "test_radius.npy", q_roll.astype("float32"))
    print(f"Saved model and metrics to {MODELS}/")


if __name__ == "__main__":
    main()
