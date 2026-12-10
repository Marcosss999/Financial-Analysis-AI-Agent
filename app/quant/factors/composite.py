"""
多因子合成模块 (Multi-Factor Combination)

支持将多个已计算的因子面板先做横截面标准化（Z-Score / Rank），再按等权或自定义权重合成为复合因子面板。
全流程按日期横截面独立计算，严格无未来函数。
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd


def _cross_sectional_scale(df: pd.DataFrame, method: Literal["zscore", "rank", "none"] = "zscore") -> pd.DataFrame:
    if method == "none":
        return df.copy()
    if method == "rank":
        return df.rank(axis=1, pct=True) - 0.5
    mean = df.mean(axis=1)
    std = df.std(axis=1).replace(0.0, np.nan)
    return df.sub(mean, axis=0).div(std, axis=0)


def combine_factors(
    factor_panels: Dict[str, pd.DataFrame],
    weights: Optional[Dict[str, float]] = None,
    scale_method: Literal["zscore", "rank", "none"] = "zscore",
) -> pd.DataFrame:
    """
    合成多个因子面板。
    某个标的在某日仅部分因子有值时，自动按有效因子的权重归一化加权（不把缺失当 0 污染截面）。
    """
    if not factor_panels:
        raise ValueError("factor_panels 不能为空")

    names = list(factor_panels.keys())
    ref = factor_panels[names[0]]

    if weights is None:
        w_map = {n: 1.0 / len(names) for n in names}
    else:
        w_map = {n: float(weights.get(n, 0.0)) for n in names}
        if sum(abs(v) for v in w_map.values()) <= 0:
            raise ValueError("多因子合成权重不能全为 0")

    weighted_sum = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)
    weight_den = pd.DataFrame(0.0, index=ref.index, columns=ref.columns)

    for name in names:
        w = w_map[name]
        if w == 0.0:
            continue
        scaled = _cross_sectional_scale(
            factor_panels[name].reindex(index=ref.index, columns=ref.columns),
            method=scale_method,
        )
        valid = scaled.notna()
        weighted_sum = weighted_sum.add(scaled.fillna(0.0) * w)
        weight_den = weight_den.add(valid.astype(float) * abs(w))

    return weighted_sum.div(weight_den.replace(0.0, np.nan))
