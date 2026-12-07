"""Draw the README figures from the data and the trained model.

    python scripts/make_figures.py
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cloudcast.forecast import HORIZON, WIN, time_split  # noqa: E402
from cloudcast.model import Forecaster  # noqa: E402

BLUE, ORANGE = "#257de0", "#f47230"
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
OUT = Path("docs")

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlecolor": TEXT,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "legend.frameon": False,
        "legend.labelcolor": TEXT,
    }
)


def overview(df: pd.DataFrame) -> None:
    n = len(df)
    tr, ca = time_split(n)
    fig, ax = plt.subplots(figsize=(10, 3.4), dpi=150)
    ax.plot(df.index, df.cpu, color=BLUE, linewidth=1.2)
    for (a, b), label in [((0, tr), "Train (70%)"), ((tr, ca), "Calibration (15%)"), ((ca, n - 1), "Test (15%)")]:
        if a:
            ax.axvline(df.index[a], color=MUTED, linewidth=0.8, linestyle="--")
        ax.text(df.index[a + (b - a) // 2], df.cpu.max() * 1.02, label, ha="center", color=MUTED, fontsize=9)
    ax.set_title("AWS EC2 CPU utilisation, 5-minute steps (14 days)")
    ax.set_ylabel("CPU %")
    ax.set_ylim(df.cpu.min() * 0.95, df.cpu.max() * 1.08)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "data_overview.png")
    plt.close(fig)


def example_forecast(df: pd.DataFrame, f: Forecaster) -> None:
    # The last full hour of the test period, with the 24 hours before it as input
    end = len(df) - HORIZON
    hist = df.cpu.iloc[end - WIN : end]
    actual = df.cpu.iloc[end - 1 : end + HORIZON]  # starts at the last input point so the line joins
    out = f.predict(hist.tolist())
    idx = df.index[end : end + HORIZON]

    fig, ax = plt.subplots(figsize=(10, 3.6), dpi=150)
    ax.plot(hist.index[-72:], hist.values[-72:], color=BLUE, linewidth=1.6, label="Actual CPU")
    ax.plot(actual.index, actual.values, color=BLUE, linewidth=1.6)
    ax.fill_between(idx, out["lower"], out["upper"], color=ORANGE, alpha=0.18, linewidth=0, label="90% range")
    ax.plot(idx, out["forecast"], color=ORANGE, linewidth=2, label="Forecast")
    ax.axvline(idx[0], color=MUTED, linewidth=0.8, linestyle="--")
    ax.text(idx[0], ax.get_ylim()[1], "  now", va="top", color=MUTED, fontsize=9)
    ax.set_ylabel("CPU %")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=3, borderaxespad=0)
    ax.set_title("Next-hour forecast on held-out data (last 6 hours shown)", pad=30)
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(OUT / "example_forecast.png")
    plt.close(fig)


def interval_widths() -> None:
    m = json.loads(Path("models/metrics.json").read_text())
    radius = np.load("models/test_radius.npy")
    fig, ax = plt.subplots(figsize=(10, 3.0), dpi=150)
    hours = np.arange(len(radius)) * 5 / 60
    ax.plot(hours, radius, color=ORANGE, linewidth=2, label=f"Rolling conformal, last 24 h of errors (covered {m['intervals']['rolling']['coverage']:.0%} of hours)")
    ax.axhline(m["intervals"]["static"]["radius"], color=BLUE, linewidth=2, label=f"Static conformal, calibration set (covered {m['intervals']['static']['coverage']:.0%} of hours)")
    ax.set_title("Width of the 90% range on the test period (smaller is more useful)")
    ax.set_xlabel("Hours into the test period")
    ax.set_ylabel("± CPU %")
    ax.set_ylim(0, m["intervals"]["static"]["radius"] * 1.6)
    ax.legend(loc="upper left", ncol=1)
    fig.tight_layout()
    fig.savefig(OUT / "interval_width.png")
    plt.close(fig)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv("data/cpu_5min.csv", parse_dates=["timestamp"]).set_index("timestamp")
    overview(data)
    example_forecast(data, Forecaster())
    interval_widths()
    print("Saved figures to docs/")
