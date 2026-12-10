"""
向量化因子回测引擎 (Vectorized Factor Backtest Engine)

核心交易纪律：
1. 严防未来函数：第 t 个 bar 收盘后产生因子信号，默认最早在第 t+1 个 bar 开盘买入（`next_open_to_open`），
   持有 h 个 bar 后于 t+1+h 开盘卖出，天然符合 A 股 T+1 交易制度且杜绝“看到收盘价再按收盘价买”。
2. 真实成交过滤：开启 `filter_untradable=True` 时，自动剔除建仓 bar（t+1）停牌或一字涨跌停的标的。
3. 多维度产出：多持有期 IC 衰减表（含 95% 块自助法 CI）、主持有期分层净值、多头/多空扣费净值与换手率、
   以及可选的 Train / Valid / Test 样本内外切分评估。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.quant.backtest.metrics import (
    QuantileBacktestOutput,
    compute_ic_series,
    compute_performance_stats,
    compute_quantile_backtest,
    summarize_ic,
)
from app.quant.data.types import MarketPanel
from app.quant.preprocessing import PreprocessConfig, preprocess_factor


class BacktestConfig(BaseModel):
    """因子回测配置"""

    horizons: List[int] = Field(
        default_factory=lambda: [1, 5, 10],
        description="评估的前向持有期列表（单位：bar；日频下即 1/5/10 个交易日）",
    )
    primary_horizon: int = Field(
        default=5, ge=1, description="主持有期（用于分层组合净值、换手与绩效主表）"
    )
    n_quantiles: int = Field(default=5, ge=2, le=10, description="分层组数（默认 5 分位）")
    round_trip_cost_bps: float = Field(
        default=20.0, ge=0.0, description="双边往返交易成本（bps，含佣金、印花税与滑点）"
    )
    entry_price_mode: Literal["next_open_to_open", "next_open_to_close"] = Field(
        default="next_open_to_open",
        description=(
            "前向收益口径：next_open_to_open(默认，t+1开盘买、t+1+h开盘卖，严格满足A股T+1)；"
            "next_open_to_close(t+1开盘买、t+h收盘卖)"
        ),
    )
    ic_method: Literal["spearman", "pearson"] = Field(default="spearman", description="IC 计算口径")
    filter_untradable: bool = Field(default=True, description="是否过滤建仓 bar 停牌/一字涨跌停标的")
    min_cross_section: int = Field(default=8, ge=3, description="单期最少有效股票数")
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig, description="横截面预处理配置")
    train_end: Optional[str] = Field(default=None, description="可选：训练集截止日期 (YYYY-MM-DD)")
    valid_end: Optional[str] = Field(default=None, description="可选：验证集截止日期 (YYYY-MM-DD)")


@dataclass
class FactorBacktestResult:
    """单因子/复合因子完整回测结果"""

    factor_name: str
    frequency: str
    n_tickers: int
    n_bars: int
    start_date: str
    end_date: str
    config: BacktestConfig
    ic_by_horizon: Dict[int, Dict[str, float]]
    primary_ic_series: pd.Series
    quantile_output: QuantileBacktestOutput
    long_only_gross_stats: Dict[str, float]
    long_only_net_stats: Dict[str, float]
    long_short_gross_stats: Dict[str, float]
    long_short_net_stats: Dict[str, float]
    avg_top_turnover: float
    avg_bottom_turnover: float
    split_ic: Dict[str, Dict[str, float]] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_summary_dict(self) -> Dict[str, Any]:
        """提取轻量汇总字典（用于列表展示与落库索引）"""
        p_ic = self.ic_by_horizon.get(self.config.primary_horizon, {})
        return _clean_json({
            "factor_name": self.factor_name,
            "frequency": self.frequency,
            "n_tickers": self.n_tickers,
            "n_bars": self.n_bars,
            "start_date": self.start_date,
            "end_date": self.end_date,
            "primary_horizon": self.config.primary_horizon,
            "ic_mean": p_ic.get("ic_mean"),
            "ic_ir": p_ic.get("ic_ir"),
            "ic_win_rate": p_ic.get("ic_win_rate"),
            "ic_ci95": [p_ic.get("ic_ci95_low"), p_ic.get("ic_ci95_high")],
            "monotonicity": self.quantile_output.monotonicity,
            "avg_top_turnover": self.avg_top_turnover,
            "long_only_net_annual_return": self.long_only_net_stats.get("annual_return"),
            "long_only_net_sharpe": self.long_only_net_stats.get("sharpe"),
            "long_short_net_annual_return": self.long_short_net_stats.get("annual_return"),
            "long_short_net_sharpe": self.long_short_net_stats.get("sharpe"),
            "long_short_net_max_drawdown": self.long_short_net_stats.get("max_drawdown"),
        })

    def to_detail_dict(self) -> Dict[str, Any]:
        """序列化为可 JSON 化 / API 返回的完整回测报告"""
        q_out = self.quantile_output
        ic_cum = self.primary_ic_series.cumsum()
        ls_gross_nav = (1.0 + q_out.long_short_gross.fillna(0.0)).cumprod()
        ls_net_nav = (1.0 + q_out.long_short_net.fillna(0.0)).cumprod()
        lo_net_nav = (1.0 + q_out.long_only_net.fillna(0.0)).cumprod()

        return _clean_json({
            "summary": self.to_summary_dict(),
            "ic_decay": {f"{h}bar": stats for h, stats in self.ic_by_horizon.items()},
            "split_ic": self.split_ic,
            "long_only_gross_stats": self.long_only_gross_stats,
            "long_only_net_stats": self.long_only_net_stats,
            "long_short_gross_stats": self.long_short_gross_stats,
            "long_short_net_stats": self.long_short_net_stats,
            "avg_top_turnover": self.avg_top_turnover,
            "avg_bottom_turnover": self.avg_bottom_turnover,
            "monotonicity": q_out.monotonicity,
            "ic_series": {
                "dates": [ts.isoformat() for ts in self.primary_ic_series.index],
                "values": self.primary_ic_series.tolist(),
                "cumulative": ic_cum.tolist(),
            },
            "quantile_nav": {
                "dates": [ts.isoformat() for ts in q_out.quantile_nav.index],
                "curves": {col: q_out.quantile_nav[col].tolist() for col in q_out.quantile_nav.columns},
                "long_only_net": lo_net_nav.tolist(),
                "long_short_gross": ls_gross_nav.tolist(),
                "long_short_net": ls_net_nav.tolist(),
            },
            "metadata": self.metadata,
        })


def compute_forward_returns(
    panel: MarketPanel,
    horizon: int,
    entry_price_mode: Literal["next_open_to_open", "next_open_to_close"] = "next_open_to_open",
    filter_untradable: bool = True,
) -> pd.DataFrame:
    """
    计算严格无未来函数的前向持有期收益率矩阵（索引对齐至信号产生时点 t）：
    - `next_open_to_open`: open[t + 1 + h] / open[t + 1] - 1
    - `next_open_to_close`: close[t + h] / open[t + 1] - 1
    """
    if horizon < 1:
        raise ValueError("horizon 必须 >= 1")
    entry = panel.open.shift(-1)
    if entry_price_mode == "next_open_to_open":
        exit_price = panel.open.shift(-(horizon + 1))
    elif entry_price_mode == "next_open_to_close":
        exit_price = panel.close.shift(-horizon)
    else:
        raise ValueError(f"不支持的 entry_price_mode: {entry_price_mode}")

    fwd = exit_price / entry.replace(0.0, np.nan) - 1.0
    if filter_untradable:
        entry_tradable = panel.tradable.astype(float).shift(-1).fillna(0.0).astype(bool)
        fwd = fwd.where(entry_tradable)
    return fwd.replace([np.inf, -np.inf], np.nan)


def _clean_json(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_clean_json(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return None if (np.isnan(v) or np.isinf(v)) else round(v, 6)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    return obj


class FactorBacktestEngine:
    """向量化单因子 / 复合因子回测引擎"""

    def run(
        self,
        factor_df: pd.DataFrame,
        panel: MarketPanel,
        config: Optional[BacktestConfig] = None,
        factor_name: str = "custom_factor",
    ) -> FactorBacktestResult:
        cfg = config or BacktestConfig()
        horizons = sorted(set(list(cfg.horizons) + [cfg.primary_horizon]))

        processed = preprocess_factor(
            factor_df=factor_df,
            config=cfg.preprocess,
            market_cap=panel.market_cap,
            industry_map=panel.industry_map,
        )

        ic_by_horizon: Dict[int, Dict[str, float]] = {}
        primary_ic_series = pd.Series(dtype=float)
        primary_fwd_ret: Optional[pd.DataFrame] = None

        for h in horizons:
            fwd = compute_forward_returns(
                panel,
                horizon=h,
                entry_price_mode=cfg.entry_price_mode,
                filter_untradable=cfg.filter_untradable,
            )
            ic_s = compute_ic_series(processed, fwd, method=cfg.ic_method, min_names=cfg.min_cross_section)
            ic_by_horizon[h] = summarize_ic(ic_s, holding_period=h)
            if h == cfg.primary_horizon:
                primary_ic_series = ic_s
                primary_fwd_ret = fwd

        assert primary_fwd_ret is not None
        q_out = compute_quantile_backtest(
            factor_df=processed,
            fwd_ret_df=primary_fwd_ret,
            n_quantiles=cfg.n_quantiles,
            holding_period=cfg.primary_horizon,
            min_names=cfg.min_cross_section,
            round_trip_cost_bps=cfg.round_trip_cost_bps,
        )

        ppy = panel.frequency.periods_per_year
        lo_gross = compute_performance_stats(q_out.long_only_gross, cfg.primary_horizon, ppy)
        lo_net = compute_performance_stats(q_out.long_only_net, cfg.primary_horizon, ppy)
        ls_gross = compute_performance_stats(q_out.long_short_gross, cfg.primary_horizon, ppy)
        ls_net = compute_performance_stats(q_out.long_short_net, cfg.primary_horizon, ppy)

        # 可选：Train / Valid / Test 样本内外切分评估（防过拟合）
        split_ic: Dict[str, Dict[str, float]] = {}
        if cfg.train_end:
            t_end = pd.Timestamp(cfg.train_end)
            split_ic["train"] = summarize_ic(primary_ic_series.loc[:t_end], cfg.primary_horizon)
            if cfg.valid_end:
                v_end = pd.Timestamp(cfg.valid_end)
                split_ic["valid"] = summarize_ic(
                    primary_ic_series.loc[(primary_ic_series.index > t_end) & (primary_ic_series.index <= v_end)],
                    cfg.primary_horizon,
                )
                split_ic["test"] = summarize_ic(primary_ic_series.loc[primary_ic_series.index > v_end], cfg.primary_horizon)
            else:
                split_ic["out_of_sample"] = summarize_ic(
                    primary_ic_series.loc[primary_ic_series.index > t_end], cfg.primary_horizon
                )

        avg_top_to = float(q_out.top_turnover.mean()) if len(q_out.top_turnover) else float("nan")
        avg_bot_to = float(q_out.bottom_turnover.mean()) if len(q_out.bottom_turnover) else float("nan")

        return FactorBacktestResult(
            factor_name=factor_name,
            frequency=panel.frequency.value,
            n_tickers=len(panel.tickers),
            n_bars=len(panel.dates),
            start_date=panel.dates[0].isoformat() if len(panel.dates) else "",
            end_date=panel.dates[-1].isoformat() if len(panel.dates) else "",
            config=cfg,
            ic_by_horizon=ic_by_horizon,
            primary_ic_series=primary_ic_series,
            quantile_output=q_out,
            long_only_gross_stats=lo_gross,
            long_only_net_stats=lo_net,
            long_short_gross_stats=ls_gross,
            long_short_net_stats=ls_net,
            avg_top_turnover=avg_top_to,
            avg_bottom_turnover=avg_bot_to,
            split_ic=split_ic,
            metadata=dict(panel.metadata),
        )
