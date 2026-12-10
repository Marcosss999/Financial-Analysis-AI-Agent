"""横截面预处理管道单测：去极值、标准化、市值/行业中性化与严格因果性检验。"""

import numpy as np
import pandas as pd

from app.quant.data import make_synthetic_panel
from app.quant.preprocessing import (
    PreprocessConfig,
    neutralize_cross_section,
    preprocess_factor,
    standardize_cross_section,
    winsorize_cross_section,
)


def test_winsorize_mad_clips_extreme_outlier():
    dates = pd.bdate_range("2024-01-01", periods=3)
    df = pd.DataFrame(
        {
            "A": [1.0, 1.0, 1.0],
            "B": [1.1, 1.1, 1.1],
            "C": [0.9, 0.9, 0.9],
            "D": [1.05, 1.05, 1.05],
            "E": [0.95, 0.95, 0.95],
            "F": [100.0, 100.0, 100.0],  # 极端异常值
        },
        index=dates,
    )
    clipped = winsorize_cross_section(df, method="mad", param=3.0)
    assert clipped["F"].max() < 5.0
    assert np.isclose(clipped["A"].iloc[0], 1.0)


def test_standardize_zscore_and_rank():
    panel = make_synthetic_panel(n_tickers=20, n_bars=40, seed=11)
    raw = panel.close.pct_change(5)

    z = standardize_cross_section(raw, method="zscore").dropna()
    assert np.allclose(z.mean(axis=1).to_numpy(), 0.0, atol=1e-10)
    assert np.allclose(z.std(axis=1).to_numpy(), 1.0, atol=1e-10)

    rk = standardize_cross_section(raw, method="rank").dropna()
    assert rk.min().min() >= -1.0 - 1e-12
    assert rk.max().max() <= 1.0 + 1e-12


def test_neutralize_removes_market_cap_and_industry_exposure():
    panel = make_synthetic_panel(n_tickers=30, n_bars=30, seed=12)
    log_mc = np.log(panel.market_cap)

    # 构造一个强依赖 log(市值) 和行业的模拟因子
    ind_bias = pd.Series(
        {t: float(i % 6) * 2.0 for i, t in enumerate(panel.tickers)},
        index=panel.tickers,
    )
    rng = np.random.default_rng(123)
    noise = pd.DataFrame(rng.normal(0, 0.3, panel.shape), index=panel.dates, columns=panel.tickers)
    biased = 1.5 * log_mc + ind_bias + noise

    resid = neutralize_cross_section(
        biased,
        market_cap=panel.market_cap,
        industry_map=panel.industry_map,
        use_market_cap=True,
        use_industry=True,
    )

    # 中性化后与 log(市值) 的横截面相关系数应趋近 0
    corrs = resid.corrwith(log_mc, axis=1)
    assert corrs.abs().max() < 1e-8

    # 中性化后每个行业的横截面均值应趋近 0
    last_row = resid.iloc[-1]
    ind_means = last_row.groupby(panel.industry_map).mean()
    assert ind_means.abs().max() < 1e-8


def test_preprocessing_is_strictly_cross_sectional_no_lookahead():
    panel = make_synthetic_panel(n_tickers=18, n_bars=50, seed=5)
    raw = -panel.close.pct_change(5)
    cfg = PreprocessConfig(
        winsorize_method="mad",
        standardize_method="zscore",
        neutralize_market_cap=True,
        neutralize_industry=True,
    )
    out1 = preprocess_factor(raw, cfg, market_cap=panel.market_cap, industry_map=panel.industry_map)

    # 剧烈扰动最后 10 天的数据，前 40 天结果必须丝毫不变
    raw_mod = raw.copy()
    raw_mod.iloc[40:] = raw_mod.iloc[40:] * 50.0 + 999.0
    out2 = preprocess_factor(raw_mod, cfg, market_cap=panel.market_cap, industry_map=panel.industry_map)

    assert np.allclose(
        out1.iloc[:40].to_numpy(),
        out2.iloc[:40].to_numpy(),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    )
