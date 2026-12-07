"""Load the trained model and turn the last 24 hours of CPU into a 1-hour forecast."""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np

from cloudcast.forecast import center

MODELS = Path(os.getenv("CLOUDCAST_MODELS", Path(__file__).resolve().parents[1] / "models"))


class Forecaster:
    def __init__(self, models_dir: Path | str = MODELS):
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
        from tensorflow import keras

        models_dir = Path(models_dir)
        meta = joblib.load(models_dir / "meta.joblib")
        self.model = keras.models.load_model(models_dir / "lstm.keras")
        self.scaler = meta["scaler"]
        self.q = float(meta["q"])
        self.win = int(meta["win"])
        self.horizon = int(meta["horizon"])
        self.coverage = float(meta["coverage"])

    def predict(self, cpu: list[float]) -> dict:
        if len(cpu) != self.win:
            raise ValueError(f"Send exactly {self.win} values (got {len(cpu)})")
        x = self.scaler.transform(np.asarray(cpu, dtype="float32").reshape(-1, 1))
        xc, level = center(x.reshape(1, self.win, 1))
        scaled = self.model.predict(xc, verbose=0) + level
        p = self.scaler.inverse_transform(scaled.reshape(-1, 1)).ravel().astype("float64")
        return {
            "forecast": np.round(p, 4).tolist(),
            "lower": np.round(p - self.q, 4).tolist(),
            "upper": np.round(p + self.q, 4).tolist(),
            "coverage": self.coverage,
            "step_minutes": 5,
        }
