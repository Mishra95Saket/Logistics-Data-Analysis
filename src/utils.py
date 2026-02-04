from __future__ import annotations

import math
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


def ensure_dir(path: str | Path) -> None:
    Path(path).mkdir(parents=True, exist_ok=True)


def date_range_days(start: str, end: str) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="D")


def weighted_choice(rng: np.random.Generator, items: list, weights: list[float], size: int):
    w = np.array(weights, dtype=float)
    w = w / w.sum()
    idx = rng.choice(len(items), size=size, replace=True, p=w)
    return [items[i] for i in idx]


def clip(a: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, a))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def save_csv(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_parquet(df: pd.DataFrame, path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def add_distance_bucket(df: pd.DataFrame, col="distance_miles") -> pd.DataFrame:
    bins = [0, 100, 250, 500, 1000, 2000, 99999]
    labels = ["0-100", "101-250", "251-500", "501-1000", "1001-2000", "2000+"]
    out = df.copy()
    out["distance_bucket"] = pd.cut(out[col], bins=bins, labels=labels, include_lowest=True)
    return out
