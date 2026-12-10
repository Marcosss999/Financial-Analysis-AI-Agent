"""
横截面选股器 (Cross-Sectional Screener)

在最新一个有效交易时点，根据单因子或多因子合成打分对股票池排序，
输出 Top-N 候选标的，便于直接联动现有的多 Agent 投委会复核与模拟盘建仓。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import numpy as np
import pandas as pd

from app.quant.data.types import MarketPanel
from app.quant.preprocessing import PreprocessConfig, preprocess_factor


@dataclass
class ScreenCandidate:
    rank: int
    ticker: str
    industry: str
    score: float
    percentile: float
    latest_close: float
    ret_5bar_pct: Optional[float]
    tradable: bool
    as_of: str


def screen_latest(
    factor_df: pd.DataFrame,
    panel: MarketPanel,
    top_n: int = 10,
    preprocess: Optional[PreprocessConfig] = None,
    only_tradable: bool = True,
) -> List[ScreenCandidate]:
    """按最后一个有有效因子的时点输出 Top-N 候选标的"""
    processed = preprocess_factor(
        factor_df=factor_df,
        config=preprocess or PreprocessConfig(),
        market_cap=panel.market_cap,
        industry_map=panel.industry_map,
    )
    valid_rows = processed.dropna(how="all")
    if valid_rows.empty:
        return []

    as_of_ts = valid_rows.index[-1]
    scores = valid_rows.loc[as_of_ts].dropna()
    if scores.empty:
        return []

    tradable_row = panel.tradable.loc[as_of_ts]
    if only_tradable:
        scores = scores[tradable_row.reindex(scores.index).fillna(False).astype(bool)]
    if scores.empty:
        return []

    pct_rank = scores.rank(pct=True)
    ordered = scores.sort_values(ascending=False).head(max(1, int(top_n)))
    ret_5 = panel.close.pct_change(periods=5, fill_method=None)

    candidates: List[ScreenCandidate] = []
    for idx, (ticker, score) in enumerate(ordered.items(), start=1):
        close_val = float(panel.close.at[as_of_ts, ticker])
        r5_raw = ret_5.at[as_of_ts, ticker] if as_of_ts in ret_5.index else np.nan
        r5_pct = round(float(r5_raw) * 100.0, 2) if pd.notna(r5_raw) and np.isfinite(r5_raw) else None
        candidates.append(
            ScreenCandidate(
                rank=idx,
                ticker=str(ticker),
                industry=panel.industry_map.get(str(ticker), "未分类"),
                score=round(float(score), 6),
                percentile=round(float(pct_rank.loc[ticker]) * 100.0, 2),
                latest_close=round(close_val, 4),
                ret_5bar_pct=r5_pct,
                tradable=bool(tradable_row.get(ticker, False)),
                as_of=as_of_ts.isoformat(),
            )
        )
    return candidates
