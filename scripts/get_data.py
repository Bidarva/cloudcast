"""Download a public AWS EC2 CPU trace and save it as data/cpu_5min.csv.

Source: Numenta Anomaly Benchmark (NAB), realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv
https://github.com/numenta/NAB  (14 days of CPU utilisation, one value every 5 minutes)
"""

from pathlib import Path

import pandas as pd

URL = (
    "https://raw.githubusercontent.com/numenta/NAB/master/data/"
    "realAWSCloudwatch/ec2_cpu_utilization_5f5533.csv"
)
OUT = Path("data/cpu_5min.csv")


def load(url: str = URL) -> pd.DataFrame:
    df = pd.read_csv(url, parse_dates=["timestamp"]).rename(columns={"value": "cpu"})
    df = df.set_index("timestamp").resample("5min").mean()
    df["cpu"] = df["cpu"].interpolate()  # fill small gaps
    return df.reset_index()


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    df = load()
    df.to_csv(OUT, index=False)
    print(f"Saved {len(df)} rows to {OUT} ({df.timestamp.min()} to {df.timestamp.max()})")
