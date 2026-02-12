#!/usr/bin/env python3
"""
Task 3: DDoS detection using regression analysis (raw log version)

Log format example:
132.192.48.69 - - [2024-03-22 18:00:54+04:00] "PUT /usr/login HTTP/1.0" ...

Method:
1. Extract timestamps from brackets
2. Aggregate requests per minute
3. Fit Huber regression baseline
4. Compute residual z-score
5. Merge consecutive anomalous minutes into attack intervals
"""

import argparse
import os
import re
from datetime import datetime
from typing import List, Tuple

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import HuberRegressor


TIMESTAMP_PATTERN = re.compile(r"\[(.*?)\]")


def parse_timestamps(path: str) -> pd.DatetimeIndex:
    timestamps: List[datetime] = []

    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            match = TIMESTAMP_PATTERN.search(line)
            if match:
                ts_string = match.group(1)
                try:
                    timestamps.append(datetime.fromisoformat(ts_string))
                except Exception:
                    continue

    if not timestamps:
        raise ValueError("No timestamps parsed from log file.")

    return pd.DatetimeIndex(pd.to_datetime(pd.Series(timestamps))).sort_values()


def merge_intervals(mask, times, min_len):
    intervals = []
    start = None

    for i, flag in enumerate(mask):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            end = i - 1
            if end - start + 1 >= min_len:
                intervals.append((times[start], times[end]))
            start = None

    if start is not None:
        end = len(mask) - 1
        if end - start + 1 >= min_len:
            intervals.append((times[start], times[end]))

    return intervals


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", required=True)
    parser.add_argument("--outdir", default="task_3")
    parser.add_argument("--z", type=float, default=2.5)
    parser.add_argument("--min-len", type=int, default=2)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    ts = parse_timestamps(args.log)

    series = pd.Series(1, index=ts)
    counts = series.resample("60s").sum().fillna(0)

    t = np.arange(len(counts))
    seconds = (counts.index.view("int64") // 1_000_000_000)
    tod = (seconds - seconds[0]) % 86400

    X = np.column_stack([
        t,
        t**2,
        np.sin(2 * np.pi * tod / 86400),
        np.cos(2 * np.pi * tod / 86400)
    ])

    y = counts.values

    model = HuberRegressor()
    model.fit(X, y)
    y_pred = model.predict(X)

    residuals = y - y_pred
    z_scores = residuals / (np.std(residuals) + 1e-9)

    attack_mask = z_scores > args.z
    intervals = merge_intervals(attack_mask, counts.index, args.min_len)

    # Save intervals
    with open(os.path.join(args.outdir, "detected_intervals.txt"), "w") as f:
        if not intervals:
            f.write("No intervals detected.\n")
        for start, end in intervals:
            f.write(f"{start} --> {end}\n")

    # Plot 1
    plt.figure(figsize=(10, 4))
    plt.plot(counts.index, counts.values)
    plt.title("Requests per minute")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "requests_per_minute.png"))
    plt.close()

    # Plot 2
    plt.figure(figsize=(10, 4))
    plt.plot(counts.index, y, label="Observed")
    plt.plot(counts.index, y_pred, label="Regression baseline")
    for start, end in intervals:
        plt.axvspan(start, end, alpha=0.2)
    plt.legend()
    plt.title("Regression baseline with detected DDoS intervals")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "regression_fit.png"))
    plt.close()

    # Plot 3
    plt.figure(figsize=(10, 4))
    plt.plot(counts.index, z_scores)
    plt.axhline(args.z, linestyle="--")
    plt.title("Residual z-score")
    plt.tight_layout()
    plt.savefig(os.path.join(args.outdir, "residuals_z.png"))
    plt.close()

    print("Detected intervals:")
    for start, end in intervals:
        print(start, "-->", end)


if __name__ == "__main__":
    main()
