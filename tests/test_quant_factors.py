"""量化因子库单测：注册表检索、数值正确性、严格无未来函数校验与分钟频扩展自检。"""

import numpy as np
import pandas as pd
import pytest

from app.quant.data import Frequency, MarketPanel, make_synthetic_panel
from app.quant.factors import (
    BaseFactor,
    FactorCategory,
    FactorMeta,
    combine_factors,
    factor_registry,
)


def test_builtin_registry_completeness_and_filtering():
    assert len(factor_registry) >= 12
    expected = {
        "rev_5d",
        "rev_20d",
        "ma_bias_20",
        "mom_60d_skip5",
        "realized_vol_20",
        "skew_20d",
        "amplitude_20d",
        "turnover_vol_20",
        "abnormal_vol_5_20",
        "amihud_20d",
        "pv_corr_20d",
        "intraday_ret_20d",
    }
    assert expected.issubset(set(factor_registry.names()))

    rev_metas = factor_registry.list_meta(category=FactorCategory.REVERSAL)
    assert {m.name for m in rev_metas} >= {"rev_5d", "rev_20d", "ma_bias_20"}

    m5_metas = factor_registry.list_meta(frequency="5m")
    assert len(m5_metas) >= 12


@pytest.mark.parametrize("factor_name", factor_registry.names())
def test_all_builtin_factors_have_no_lookahead_bias(factor_name: str):
    """硬纪律测试：截断 t+1 及之后的数据再计算因子，t 日及之前的因子值必须完全一致。"""
    panel = make_synthetic_panel(n_tickers=12, n_bars=120, seed=7)
    cutoff = panel.dates[85]
    truncated = panel.slice_upto(cutoff)

    factor = factor_registry.create(factor_name)
    full_vals = factor(panel).loc[:cutoff]
    trunc_vals = factor(truncated)

    assert full_vals.index.equals(trunc_vals.index)
    assert list(full_vals.columns) == list(trunc_vals.columns)
    assert np.allclose(
        full_vals.to_numpy(dtype=float),
        trunc_vals.to_numpy(dtype=float),
        rtol=1e-10,
        atol=1e-10,
        equal_nan=True,
    ), f"因子 {factor_name} 疑似存在未来函数！"


def test_rev_5d_exact_formula():
    panel = make_synthetic_panel(n_tickers=5, n_bars=30, seed=1)
    factor = factor_registry.create("rev_5d", window=5)
    out = factor(panel)
    expected = -(panel.close / panel.close.shift(5) - 1.0)
    assert np.allclose(out.to_numpy(), expected.to_numpy(), equal_nan=True)


def test_minute_frequency_and_intraday_aggregation_hook():
    """验证架构天然支持 5m 分钟面板计算，以及未来日频因子读取分钟面板的扩展点。"""
    m5_panel = make_synthetic_panel(n_tickers=8, n_bars=160, seed=3, frequency=Frequency.M5)
    assert m5_panel.frequency == Frequency.M5
    assert m5_panel.frequency.bars_per_day == 48
    assert m5_panel.frequency.periods_per_year == 252 * 48

    rev = factor_registry.create("rev_5d")(m5_panel)
    assert rev.shape == m5_panel.shape
    assert rev.iloc[10:].notna().all().all()

    # 演示一个基于 5m 分钟面板聚合的日频自定义因子接口
    class DummyIntradaySkewDailyFactor(BaseFactor):
        meta = FactorMeta(
            name="_test_intraday_agg",
            display_name="测试分钟聚合因子",
            category=FactorCategory.INTRADAY_PATTERN,
            description="使用 5m 子频面板按日聚合波动率",
            supported_frequencies=[Frequency.D1],
            required_fields=["close"],
            required_intraday_freq=Frequency.M5,
            lookback=1,
        )

        def compute(self, panel: MarketPanel) -> pd.DataFrame:
            sub = panel.get_intraday(Frequency.M5)
            assert sub is not None
            daily_vol = sub.returns.groupby(sub.dates.normalize()).std()
            return -daily_vol

    daily_panel = make_synthetic_panel(n_tickers=8, n_bars=5, seed=3, frequency=Frequency.D1)
    with pytest.raises(ValueError, match="分钟面板"):
        DummyIntradaySkewDailyFactor()(daily_panel)

    daily_with_m5 = MarketPanel(
        frequency=Frequency.D1,
        fields=daily_panel.fields,
        industry_map=daily_panel.industry_map,
        intraday_panels={Frequency.M5: m5_panel},
    )
    agg_out = DummyIntradaySkewDailyFactor()(daily_with_m5)
    assert agg_out.shape == daily_panel.shape


def test_combine_factors_ignores_partial_nans():
    panel = make_synthetic_panel(n_tickers=10, n_bars=60, seed=9)
    f1 = factor_registry.create("rev_5d")(panel)
    f2 = factor_registry.create("realized_vol_20")(panel)
    # 人为将某一格 f2 置 NaN，验证不会把整个合成结果污染成 NaN
    f2.iloc[-1, 0] = np.nan

    combo = combine_factors({"rev_5d": f1, "realized_vol_20": f2}, weights={"rev_5d": 0.6, "realized_vol_20": 0.4})
    assert combo.shape == f1.shape
    assert np.isfinite(combo.iloc[-1, 0])
