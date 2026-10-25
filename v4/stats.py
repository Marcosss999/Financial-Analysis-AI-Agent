"""v4 评测用的小统计工具(只依赖 numpy)：Wilson 区间、自助法区间、按任务配对的自助法差值。"""
import math
from typing import Sequence, Tuple

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> Tuple[float, float, float]:
    """比例的 Wilson 置信区间，返回 (p, lo, hi)；n=0 时返回 nan"""
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return p, max(0.0, centre - half), min(1.0, centre + half)


def bootstrap_ci(values: Sequence[float], n_boot: int = 2000, alpha: float = 0.05, seed: int = 0) -> Tuple[float, float, float]:
    """均值及其自助法区间，返回 (mean, lo, hi)；空输入返回 nan"""
    v = np.asarray([x for x in values if x is not None and not (isinstance(x, float) and math.isnan(x))], dtype=float)
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(axis=1)
    return float(v.mean()), float(np.quantile(means, alpha / 2)), float(np.quantile(means, 1 - alpha / 2))


def paired_bootstrap_diff(a: Sequence[float], b: Sequence[float], n_boot: int = 2000, alpha: float = 0.05,
                          seed: int = 0) -> Tuple[float, float, float]:
    """按任务配对：mean(a - b) 及自助法区间。a、b 必须按同一任务顺序对齐。"""
    if len(a) != len(b):
        raise ValueError("a 与 b 长度必须一致(按任务对齐)")
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    return bootstrap_ci(d.tolist(), n_boot=n_boot, alpha=alpha, seed=seed)
