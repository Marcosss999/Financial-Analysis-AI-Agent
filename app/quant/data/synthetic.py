"""
合成面板数据生成器 (Synthetic Panel Generator)

严格声明：仅用于离线单测、算法正确性自检与防未来函数验证，绝不能冒充真实 A 股市场表现。
- `planted_signal = 0.0`：纯随机游走噪声，用于验证回测流程不会凭空制造显著 IC。
- `planted_signal > 0.0`：在次期收益中植入“5 期短期反转效应”，用于验证 `rev_5d` 等反转因子能被准确检出。
支持日频 (1d) 与分钟频 (5m/15m 等) 面板生成。
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from app.quant.data.panel_store import build_panel_from_frames
from app.quant.data.types import Frequency, MarketPanel

_SYNTH_INDUSTRIES = ["食品饮料", "银行", "电子", "电力设备", "医药生物", "汽车"]


def _make_datetime_index(n_bars: int, frequency: Frequency, start: str = "2023-01-03") -> pd.DatetimeIndex:
    if frequency == Frequency.D1:
        return pd.bdate_range(start=start, periods=n_bars)

    # A 股分钟线时间戳：09:30-11:30, 13:00-15:00
    step_min = int(frequency.value[:-1])
    n_days = int(np.ceil(n_bars / frequency.bars_per_day)) + 1
    days = pd.bdate_range(start=start, periods=n_days)
    timestamps: List[pd.Timestamp] = []
    for day in days:
        am = pd.date_range(day + pd.Timedelta(hours=9, minutes=30 + step_min), day + pd.Timedelta(hours=11, minutes=30), freq=f"{step_min}min")
        pm = pd.date_range(day + pd.Timedelta(hours=13, minutes=step_min), day + pd.Timedelta(hours=15, minutes=0), freq=f"{step_min}min")
        timestamps.extend(am)
        timestamps.extend(pm)
        if len(timestamps) >= n_bars:
            break
    return pd.DatetimeIndex(timestamps[:n_bars])


def make_synthetic_panel(
    n_tickers: int = 24,
    n_bars: int = 320,
    seed: int = 42,
    planted_signal: float = 0.0,
    frequency: Frequency = Frequency.D1,
    start: str = "2023-01-03",
) -> MarketPanel:
    """生成带完整 OHLCV + amount + turnover + market_cap + industry_map 的合成面板"""
    freq = Frequency.parse(frequency)
    rng = np.random.default_rng(seed)
    dt_index = _make_datetime_index(n_bars, freq, start=start)

    frames: Dict[str, pd.DataFrame] = {}
    industry_map: Dict[str, str] = {}
    vol_scale = 1.0 / np.sqrt(freq.bars_per_day)

    for i in range(n_tickers):
        code = f"{600000 + i:06d}"
        industry_map[code] = _SYNTH_INDUSTRIES[i % len(_SYNTH_INDUSTRIES)]
        sigma = (0.012 + 0.012 * rng.random()) * vol_scale
        rets = rng.normal(0.0, sigma, n_bars)

        if planted_signal > 0.0:
            # 植入可观测的 5 期短期反转效应（严格因果：仅依赖 t-5..t-1 影响 t）
            for t in range(5, n_bars):
                past5 = rets[t - 5 : t].sum()
                rets[t] += -planted_signal * np.sign(past5) * sigma * 0.55 * min(abs(past5) / (sigma * 2.2), 2.0)

        close_vals = np.empty(n_bars, dtype=float)
        open_vals = np.empty(n_bars, dtype=float)
        high_vals = np.empty(n_bars, dtype=float)
        low_vals = np.empty(n_bars, dtype=float)
        vol_vals = np.empty(n_bars, dtype=float)
        amt_vals = np.empty(n_bars, dtype=float)
        turn_vals = np.empty(n_bars, dtype=float)
        mcap_vals = np.empty(n_bars, dtype=float)

        price = 20.0 + 80.0 * rng.random()
        float_shares = (5e8 + 2e9 * rng.random())  # 流通股本

        for t in range(n_bars):
            o = max(0.5, price * (1.0 + rng.normal(0.0, sigma * 0.25)))
            c = max(0.5, price * (1.0 + rets[t]))
            hi = max(o, c) * (1.0 + abs(rng.normal(0.0, sigma * 0.35)))
            lo = max(0.2, min(o, c) * (1.0 - abs(rng.normal(0.0, sigma * 0.35))))
            base_turn = (0.8 + 2.5 * rng.random()) / freq.bars_per_day
            turn = max(0.05, base_turn * (1.0 + 0.6 * abs(rets[t]) / max(sigma, 1e-6)))
            vol_shares = float_shares * (turn / 100.0)
            vol_lots = vol_shares / 100.0  # A 股常用成交量单位：手

            open_vals[t] = round(o, 4)
            high_vals[t] = round(hi, 4)
            low_vals[t] = round(lo, 4)
            close_vals[t] = round(c, 4)
            vol_vals[t] = round(vol_lots, 2)
            amt_vals[t] = round(vol_shares * c, 2)
            turn_vals[t] = round(turn, 4)
            mcap_vals[t] = round(float_shares * c / 1e8, 4)  # 亿元
            price = c

        frames[code] = pd.DataFrame(
            {
                "open": open_vals,
                "high": high_vals,
                "low": low_vals,
                "close": close_vals,
                "volume": vol_vals,
                "amount": amt_vals,
                "turnover": turn_vals,
                "market_cap": mcap_vals,
            },
            index=dt_index,
        )

    return build_panel_from_frames(
        frames=frames,
        frequency=freq,
        industry_map=industry_map,
        metadata={
            "data_source": "synthetic",
            "universe_name": f"synthetic_{n_tickers}",
            "planted_signal": planted_signal,
            "seed": seed,
        },
    )
