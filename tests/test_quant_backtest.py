"""因子回测引擎、A股成交过滤、持久化存储与服务编排端到端测试（全离线）。"""

import ast
from pathlib import Path

import numpy as np
import pandas as pd

from app.models.quant_schemas import (
    FactorBacktestRequest,
    FactorCorrelationRequest,
    FactorScreenRequest,
)
from app.quant.backtest import BacktestConfig, FactorBacktestEngine, compute_forward_returns
from app.quant.data import BaseBarProvider, Frequency, PanelStore, make_synthetic_panel
from app.quant.factors import factor_registry
from app.quant.store import QuantStore
from app.services.quant_service import QuantService


def test_zero_signal_does_not_fabricate_significance():
    """零信号合成数据：验证回测引擎不会凭空造出显著正 IC（95% CI 应包含 0）。"""
    panel = make_synthetic_panel(n_tickers=24, n_bars=300, seed=0, planted_signal=0.0)
    factor_df = factor_registry.create("rev_5d")(panel)
    cfg = BacktestConfig(horizons=[1, 5], primary_horizon=5, n_quantiles=5, round_trip_cost_bps=20.0)
    res = FactorBacktestEngine().run(factor_df, panel, config=cfg, factor_name="rev_5d")

    ic5 = res.ic_by_horizon[5]
    assert ic5["n_periods"] > 200
    assert abs(ic5["ic_mean"]) < 0.08
    assert ic5["ic_ci95_low"] <= 0.0 <= ic5["ic_ci95_high"]


def test_planted_reversal_signal_is_detected_and_costs_reduce_net_return():
    """植入 5 日反转信号：rev_5d 应测出显著正 IC（CI 下界 > 0）、正多空价差，且扣费净收益低于毛收益。"""
    panel = make_synthetic_panel(n_tickers=28, n_bars=320, seed=42, planted_signal=1.8)
    factor_df = factor_registry.create("rev_5d")(panel)
    cfg = BacktestConfig(
        horizons=[1, 5, 10],
        primary_horizon=1,
        n_quantiles=5,
        round_trip_cost_bps=25.0,
        entry_price_mode="next_open_to_close",
        train_end=panel.dates[160].strftime("%Y-%m-%d"),
        valid_end=panel.dates[240].strftime("%Y-%m-%d"),
    )
    res = FactorBacktestEngine().run(factor_df, panel, config=cfg, factor_name="rev_5d")

    ic1 = res.ic_by_horizon[1]
    assert ic1["ic_mean"] > 0.05
    assert ic1["ic_ci95_low"] > 0.0
    assert res.quantile_output.monotonicity > 0.5
    assert res.long_short_gross_stats["total_return"] > res.long_short_net_stats["total_return"]
    assert res.avg_top_turnover > 0.0
    assert set(res.split_ic.keys()) == {"train", "valid", "test"}


def test_a_share_untradable_filter_blocks_suspended_and_limit_up():
    """验证停牌 (volume=0) 与一字涨停 (high==low 且涨幅>=9.8%) 在建仓日会被准确屏蔽。"""
    panel = make_synthetic_panel(n_tickers=6, n_bars=30, seed=10)
    t_sig = 10
    t_entry = t_sig + 1
    col_susp = panel.tickers[0]
    col_lim = panel.tickers[1]

    # 构造停牌与一字涨停
    panel.fields["volume"].iloc[t_entry, 0] = 0.0
    prev_c = panel.fields["close"].iloc[t_entry - 1, 1]
    limit_p = round(prev_c * 1.10, 4)
    panel.fields["open"].iloc[t_entry, 1] = limit_p
    panel.fields["high"].iloc[t_entry, 1] = limit_p
    panel.fields["low"].iloc[t_entry, 1] = limit_p
    panel.fields["close"].iloc[t_entry, 1] = limit_p

    # 重算 tradable 掩码
    from app.quant.data.panel_store import compute_a_share_tradable_mask

    panel.fields["tradable"] = compute_a_share_tradable_mask(
        panel.open, panel.high, panel.low, panel.close, panel.volume, frequency=Frequency.D1
    )
    assert not bool(panel.tradable.iloc[t_entry, 0])
    assert not bool(panel.tradable.iloc[t_entry, 1])

    fwd_filtered = compute_forward_returns(panel, horizon=5, filter_untradable=True)
    assert np.isnan(fwd_filtered.iloc[t_sig][col_susp])
    assert np.isnan(fwd_filtered.iloc[t_sig][col_lim])


def test_panel_store_frequency_partitioned_cache_and_custom_provider(tmp_path: Path):
    """验证 PanelStore 按频率分目录缓存，并支持未来注册分钟频 Provider。"""
    class Mock5mProvider(BaseBarProvider):
        def supports(self, frequency: Frequency) -> bool:
            return frequency == Frequency.M5

        def fetch_bars(self, ticker, start, end, frequency=Frequency.M5, timeout=8.0):
            idx = pd.date_range("2024-01-02 09:35:00", periods=40, freq="5min")
            return pd.DataFrame({
                "datetime": idx,
                "open": np.linspace(10.0, 11.0, 40),
                "high": np.linspace(10.2, 11.2, 40),
                "low": np.linspace(9.8, 10.8, 40),
                "close": np.linspace(10.1, 11.1, 40),
                "volume": np.full(40, 1000.0),
                "amount": np.full(40, 10500.0),
                "turnover": np.full(40, 0.2),
            })

    store = PanelStore(cache_dir=tmp_path)
    store.register_provider(Mock5mProvider())

    counts = store.sync_universe(["600519", "000858"], "2024-01-01", "2024-01-05", frequency=Frequency.M5)
    assert counts == {"600519": 40, "000858": 40}
    assert (tmp_path / "5m" / "600519.csv").exists()

    panel = store.load_panel(
        ["600519", "000858"], "2024-01-01", "2024-01-05", frequency=Frequency.M5, allow_fetch=False, min_bars=10
    )
    assert panel.frequency == Frequency.M5
    assert panel.shape == (40, 2)


def test_quant_service_end_to_end_backtest_correlation_screen_and_store(tmp_path: Path):
    """服务层端到端：单因子回测、复合因子回测、SQLite 持久化查询、相关性矩阵与截面选股。"""
    qstore = QuantStore(":memory:")
    service = QuantService(store=qstore, panel_store=PanelStore(cache_dir=tmp_path))

    # 1. 因子库与股票池查询
    flist = service.list_factors()
    assert flist.total >= 12
    universes = service.list_universes()
    assert any(u.name == "hs300_core" for u in universes)

    # 2. 单因子回测并落库
    bt_resp = service.run_backtest(
        FactorBacktestRequest(
            factor_name="rev_5d",
            use_synthetic=True,
            synthetic_planted_signal=1.2,
            config=BacktestConfig(horizons=[1, 5], primary_horizon=5),
        )
    )
    assert bt_resp.run_id.startswith("qbt_")
    assert bt_resp.summary["factor_name"] == "rev_5d"
    assert "ic_series" in bt_resp.detail and "quantile_nav" in bt_resp.detail

    # 3. 多因子合成回测
    comp_resp = service.run_backtest(
        FactorBacktestRequest(
            composite_factors={"rev_5d": 0.6, "realized_vol_20": 0.4},
            use_synthetic=True,
            synthetic_planted_signal=1.2,
        )
    )
    assert comp_resp.factor_name.startswith("composite(")

    # 4. 持久化历史复盘
    runs = service.list_runs(limit=10)
    assert len(runs) == 2
    rec = service.get_run(bt_resp.run_id)
    assert rec is not None and rec["factor_name"] == "rev_5d"

    # 5. 因子相关性矩阵
    corr_resp = service.compute_correlation(
        FactorCorrelationRequest(
            factor_names=["rev_5d", "rev_20d", "realized_vol_20"],
            use_synthetic=True,
        )
    )
    assert corr_resp.matrix["rev_5d"]["rev_5d"] == 1.0
    assert corr_resp.matrix["rev_5d"]["rev_20d"] is not None

    # 6. 最新截面选股
    screen_resp = service.screen(
        FactorScreenRequest(
            factor_name="rev_5d",
            top_n=5,
            use_synthetic=True,
        )
    )
    assert len(screen_resp.candidates) == 5
    assert screen_resp.candidates[0].rank == 1
    assert screen_resp.candidates[0].score >= screen_resp.candidates[-1].score


def test_router_and_main_syntax_valid():
    """确保路由层与入口文件语法无误（即使当前离线环境未装 fastapi 也可校验）。"""
    root = Path(__file__).resolve().parent.parent
    for rel in ("app/api/quant_router.py", "app/core/container.py", "main.py"):
        src = (root / rel).read_text(encoding="utf-8")
        ast.parse(src, filename=rel)
