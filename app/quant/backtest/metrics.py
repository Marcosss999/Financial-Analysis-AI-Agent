"""
因子评估与统计指标引擎 (Factor Evaluation & Statistical Metrics)

在继承 `experiments/metrics.py` 严谨统计思路（Spearman RankIC、块自助法 95% CI）的基础上，
全面补齐工业级因子评估指标：
- 多持有期 IC / RankIC 序列、IC_IR、IC 胜率、累计 IC
- 非重叠定期调仓分层（Quantile）收益与净值曲线
- 双边真实换手率与扣费（佣金/印花税/滑点）净值
- 年化收益、波动率、夏普比率、最大回撤、卡玛比率、单调性检验
- 多因子截面平均相关性矩阵
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Literal, Sequence, Tuple

import numpy as np
import pandas as pd


def compute_ic_series(
    factor_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
    method: Literal["spearman", "pearson"] = "spearman",
    min_names: int = 8,
) -> pd.Series:
    """
    计算每个时点的横截面 IC（RankIC 或 Pearson IC）。
    先取 factor 与 fwd_ret 共同非空掩码再排序求相关，避免缺失位置差异引入秩偏差。
    """
    aligned_f, aligned_r = factor_df.align(fwd_ret_df, join="inner")
    valid = aligned_f.notna() & aligned_r.notna()
    counts = valid.sum(axis=1)

    f = aligned_f.where(valid)
    r = aligned_r.where(valid)
    if method == "spearman":
        f = f.rank(axis=1, method="average")
        r = r.rank(axis=1, method="average")

    # 常量行 std=0 时 corrwith 会产出 NaN，属于正常过滤
    with np.errstate(divide="ignore", invalid="ignore"):
        ic = f.corrwith(r, axis=1)
    ic = ic.where(counts >= min_names).dropna()
    ic.name = f"{method}_ic"
    return ic


def block_bootstrap_ci(
    values: Sequence[float] | pd.Series,
    n_boot: int = 1000,
    block: int = 5,
    alpha: float = 0.05,
    seed: int = 0,
) -> Tuple[float, float, float]:
    """
    序列均值的块自助法置信区间（块长 >= 持有期，处理前向收益重叠导致的序列自相关）。
    返回 (mean, ci_low, ci_high)。
    """
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    block = max(1, int(block))
    if n < block * 3:
        return (float(arr.mean()), float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, n - block + 1, size=(n_boot, n_blocks))
    offsets = np.arange(block)
    idx = (starts[:, :, None] + offsets[None, None, :]).reshape(n_boot, -1)[:, :n]
    means = arr[idx].mean(axis=1)
    return (
        float(arr.mean()),
        float(np.quantile(means, alpha / 2.0)),
        float(np.quantile(means, 1.0 - alpha / 2.0)),
    )


def summarize_ic(ic_series: pd.Series, holding_period: int = 5, seed: int = 0) -> Dict[str, float]:
    """汇总单个持有期的 IC 指标"""
    ic = ic_series.dropna()
    n = len(ic)
    if n == 0:
        return {
            "n_periods": 0,
            "ic_mean": float("nan"),
            "ic_std": float("nan"),
            "ic_ir": float("nan"),
            "ic_win_rate": float("nan"),
            "ic_ci95_low": float("nan"),
            "ic_ci95_high": float("nan"),
        }
    mean, lo, hi = block_bootstrap_ci(ic.to_numpy(), block=max(5, holding_period), seed=seed)
    std = float(ic.std(ddof=1)) if n > 1 else float("nan")
    ir = float(mean / std) if n > 1 and np.isfinite(std) and std > 0 else float("nan")
    win_rate = float((ic > 0).mean())
    return {
        "n_periods": int(n),
        "ic_mean": mean,
        "ic_std": std,
        "ic_ir": ir,
        "ic_win_rate": win_rate,
        "ic_ci95_low": lo,
        "ic_ci95_high": hi,
    }


@dataclass
class QuantileBacktestOutput:
    """分层组合回测原始时序结果"""

    quantile_returns: pd.DataFrame          # index=rebalance_ts, columns=["Q1", ..., "Qn"]
    quantile_nav: pd.DataFrame              # 各分位净值曲线（初始 1.0）
    long_only_gross: pd.Series              # 最高分位(Qn)毛收益
    long_only_net: pd.Series                # 最高分位(Qn)扣费净收益
    long_short_gross: pd.Series             # 多空(Qn - Q1)毛收益
    long_short_net: pd.Series               # 多空(Qn - Q1)扣费净收益
    top_turnover: pd.Series                 # 最高分位单边换手率 [0, 1]
    bottom_turnover: pd.Series              # 最低分位单边换手率 [0, 1]
    monotonicity: float                     # 分位序号 1..N 与各组平均收益的 Spearman 相关系数


def compute_quantile_backtest(
    factor_df: pd.DataFrame,
    fwd_ret_df: pd.DataFrame,
    n_quantiles: int = 5,
    holding_period: int = 5,
    min_names: int = 10,
    round_trip_cost_bps: float = 20.0,
) -> QuantileBacktestOutput:
    """
    非重叠定期调仓分层回测：
    - 每隔 `holding_period` 个 bar 调仓一次，避免重叠持有期导致的复利净值失真。
    - 精确计算每期换手率 `turnover = 0.5 * sum(|w_t - w_{t-1}|)`，
      并按 `turnover * round_trip_cost_bps / 1e4` 扣除往返成本（100% 换仓 = 卖旧 + 买新 = 1 次双边往返）。
    """
    aligned_f, aligned_r = factor_df.align(fwd_ret_df, join="inner")
    valid_mask = aligned_f.notna() & aligned_r.notna()
    eligible_dates = aligned_f.index[valid_mask.sum(axis=1) >= max(min_names, n_quantiles)]

    q_cols = [f"Q{i}" for i in range(1, n_quantiles + 1)]
    if len(eligible_dates) == 0:
        empty_df = pd.DataFrame(columns=q_cols, dtype=float)
        empty_s = pd.Series(dtype=float)
        return QuantileBacktestOutput(
            quantile_returns=empty_df,
            quantile_nav=empty_df,
            long_only_gross=empty_s,
            long_only_net=empty_s,
            long_short_gross=empty_s,
            long_short_net=empty_s,
            top_turnover=empty_s,
            bottom_turnover=empty_s,
            monotonicity=float("nan"),
        )

    # 在原始时间轴上按 holding_period 步长采样调仓日，确保相邻两期收益无重叠
    all_positions = {ts: idx for idx, ts in enumerate(aligned_f.index)}
    rebalance_dates: List[pd.Timestamp] = []
    last_pos = -holding_period
    for ts in eligible_dates:
        pos = all_positions[ts]
        if pos - last_pos >= holding_period:
            rebalance_dates.append(ts)
            last_pos = pos

    cost_rate = round_trip_cost_bps / 1e4
    q_ret_rows: List[List[float]] = []
    top_to_list: List[float] = []
    bot_to_list: List[float] = []
    lo_gross_list: List[float] = []
    lo_net_list: List[float] = []
    ls_gross_list: List[float] = []
    ls_net_list: List[float] = []

    prev_top_w: Dict[str, float] = {}
    prev_bot_w: Dict[str, float] = {}

    for step_idx, ts in enumerate(rebalance_dates):
        f_row = aligned_f.loc[ts]
        r_row = aligned_r.loc[ts]
        ok = f_row.notna() & r_row.notna()
        f_v = f_row[ok]
        r_v = r_row[ok]

        # 按升序稳定排序切分等数量分位组：Q1 最低，Qn 最高
        order = np.argsort(f_v.to_numpy(dtype=float), kind="mergesort")
        n = len(order)
        bins = np.floor(np.arange(n) * n_quantiles / n).astype(int)
        bins = np.clip(bins, 0, n_quantiles - 1)

        tickers_sorted = f_v.index.to_numpy()[order]
        rets_sorted = r_v.to_numpy(dtype=float)[order]

        row_rets: List[float] = []
        top_w: Dict[str, float] = {}
        bot_w: Dict[str, float] = {}
        for q in range(n_quantiles):
            sel = bins == q
            q_mean = float(rets_sorted[sel].mean()) if sel.any() else float("nan")
            row_rets.append(q_mean)
            if q == 0 and sel.any():
                w_val = 1.0 / float(sel.sum())
                bot_w = {str(t): w_val for t in tickers_sorted[sel]}
            if q == n_quantiles - 1 and sel.any():
                w_val = 1.0 / float(sel.sum())
                top_w = {str(t): w_val for t in tickers_sorted[sel]}

        if step_idx == 0:
            # 首次建仓按单边买入成本（0.5 * 双边往返成本）计提
            top_to = 0.5
            bot_to = 0.5
        else:
            all_top_keys = set(prev_top_w) | set(top_w)
            top_to = 0.5 * sum(abs(top_w.get(k, 0.0) - prev_top_w.get(k, 0.0)) for k in all_top_keys)
            all_bot_keys = set(prev_bot_w) | set(bot_w)
            bot_to = 0.5 * sum(abs(bot_w.get(k, 0.0) - prev_bot_w.get(k, 0.0)) for k in all_bot_keys)

        prev_top_w, prev_bot_w = top_w, bot_w

        top_ret = row_rets[-1]
        bot_ret = row_rets[0]
        lo_g = top_ret
        lo_n = top_ret - top_to * cost_rate
        ls_g = top_ret - bot_ret
        ls_n = ls_g - (top_to + bot_to) * cost_rate

        q_ret_rows.append(row_rets)
        top_to_list.append(top_to)
        bot_to_list.append(bot_to)
        lo_gross_list.append(lo_g)
        lo_net_list.append(lo_n)
        ls_gross_list.append(ls_g)
        ls_net_list.append(ls_n)

    idx = pd.DatetimeIndex(rebalance_dates)
    q_ret_df = pd.DataFrame(q_ret_rows, index=idx, columns=q_cols)
    q_nav_df = (1.0 + q_ret_df.fillna(0.0)).cumprod()

    mean_by_q = q_ret_df.mean(axis=0).to_numpy(dtype=float)
    if np.all(np.isfinite(mean_by_q)) and np.std(mean_by_q) > 0:
        mono = float(pd.Series(np.arange(1, n_quantiles + 1)).corr(pd.Series(mean_by_q), method="spearman"))
    else:
        mono = float("nan")

    return QuantileBacktestOutput(
        quantile_returns=q_ret_df,
        quantile_nav=q_nav_df,
        long_only_gross=pd.Series(lo_gross_list, index=idx, name="long_only_gross"),
        long_only_net=pd.Series(lo_net_list, index=idx, name="long_only_net"),
        long_short_gross=pd.Series(ls_gross_list, index=idx, name="long_short_gross"),
        long_short_net=pd.Series(ls_net_list, index=idx, name="long_short_net"),
        top_turnover=pd.Series(top_to_list, index=idx, name="top_turnover"),
        bottom_turnover=pd.Series(bot_to_list, index=idx, name="bottom_turnover"),
        monotonicity=mono,
    )


def compute_performance_stats(
    period_returns: pd.Series,
    holding_period: int = 5,
    periods_per_year: int = 252,
) -> Dict[str, float]:
    """根据非重叠周期收益率序列计算标准绩效与风险指标"""
    r = period_returns.dropna()
    n = len(r)
    if n == 0:
        return {
            "n_periods": 0,
            "total_return": float("nan"),
            "annual_return": float("nan"),
            "annual_volatility": float("nan"),
            "sharpe": float("nan"),
            "max_drawdown": float("nan"),
            "calmar": float("nan"),
            "win_rate": float("nan"),
        }

    nav = (1.0 + r).cumprod()
    total_ret = float(nav.iloc[-1] - 1.0)
    rebal_per_year = float(periods_per_year) / max(1, int(holding_period))

    if nav.iloc[-1] > 0:
        annual_ret = float(nav.iloc[-1] ** (rebal_per_year / n) - 1.0)
    else:
        annual_ret = -1.0

    std = float(r.std(ddof=1)) if n > 1 else 0.0
    annual_vol = float(std * np.sqrt(rebal_per_year)) if n > 1 else float("nan")
    sharpe = (
        float((r.mean() / std) * np.sqrt(rebal_per_year))
        if n > 1 and std > 0
        else float("nan")
    )

    peak = nav.cummax()
    dd = nav / peak - 1.0
    max_dd = float(dd.min())
    calmar = float(annual_ret / abs(max_dd)) if abs(max_dd) > 1e-12 else float("nan")

    return {
        "n_periods": int(n),
        "total_return": total_ret,
        "annual_return": annual_ret,
        "annual_volatility": annual_vol,
        "sharpe": sharpe,
        "max_drawdown": max_dd,
        "calmar": calmar,
        "win_rate": float((r > 0).mean()),
    }


def compute_factor_correlation(
    factor_panels: Dict[str, pd.DataFrame],
    method: Literal["spearman", "pearson"] = "spearman",
    min_names: int = 5,
) -> pd.DataFrame:
    """计算多个因子之间的平均横截面相关性矩阵（用于共线性排查与去重）"""
    names = list(factor_panels.keys())
    mat = pd.DataFrame(np.eye(len(names)), index=names, columns=names, dtype=float)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            ic_s = compute_ic_series(
                factor_panels[names[i]],
                factor_panels[names[j]],
                method=method,
                min_names=min_names,
            )
            corr = float(ic_s.mean()) if len(ic_s) > 0 else float("nan")
            mat.iloc[i, j] = corr
            mat.iloc[j, i] = corr
    return mat
