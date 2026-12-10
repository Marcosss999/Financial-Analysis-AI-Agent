"""
横截面因子预处理管道 (Cross-Sectional Factor Preprocessing Pipeline)

核心约束：所有处理均严格按交易时点（行 / 横截面）独立计算，绝不跨时点使用未来统计量，杜绝前视偏差。

支持标准量化流水线（按顺序执行，每一步均可配置开关）：
1. 去极值 (Winsorize)：MAD 中位数绝对偏差 / Sigma / 分位数缩尾
2. 缺失值填充 (FillNA)：保留 NaN / 截面中位数 / 补 0
3. 中性化 (Neutralize)：对 log(市值) 与行业哑变量做横截面 OLS 回归取残差
4. 标准化 (Standardize)：截面 Z-Score / 秩标准化 Rank([-1, 1])
"""

from __future__ import annotations

from typing import Dict, Literal, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field


class PreprocessConfig(BaseModel):
    """因子横截面预处理配置"""

    winsorize_method: Literal["none", "mad", "sigma", "quantile"] = Field(
        default="mad", description="去极值方式: none / mad / sigma / quantile"
    )
    winsorize_param: float = Field(
        default=3.0,
        gt=0.0,
        description="去极值参数：mad/sigma 为倍数(如 3.0)；quantile 为单侧截断比例(如 0.025)",
    )
    fillna_method: Literal["none", "median", "zero"] = Field(
        default="none", description="缺失值处理: none(保留NaN) / median(截面中位数) / zero"
    )
    neutralize_market_cap: bool = Field(default=False, description="是否做对数市值中性化")
    neutralize_industry: bool = Field(default=False, description="是否做行业中性化")
    standardize_method: Literal["none", "zscore", "rank"] = Field(
        default="zscore", description="截面标准化方式: none / zscore / rank"
    )


def winsorize_cross_section(
    factor_df: pd.DataFrame,
    method: Literal["none", "mad", "sigma", "quantile"] = "mad",
    param: float = 3.0,
) -> pd.DataFrame:
    if method == "none":
        return factor_df.copy()

    df = factor_df.astype(float).copy()
    if method == "mad":
        med = df.median(axis=1)
        mad = df.sub(med, axis=0).abs().median(axis=1)
        scale = 1.4826 * mad
        upper = med + param * scale
        lower = med - param * scale
        valid_scale = scale > 0
        clipped = df.clip(lower=lower, upper=upper, axis=0)
        return df.where(~valid_scale, clipped)

    if method == "sigma":
        mean = df.mean(axis=1)
        std = df.std(axis=1)
        upper = mean + param * std
        lower = mean - param * std
        valid_std = std > 0
        clipped = df.clip(lower=lower, upper=upper, axis=0)
        return df.where(~valid_std, clipped)

    if method == "quantile":
        q = param if param < 0.5 else 0.025
        lower = df.quantile(q, axis=1)
        upper = df.quantile(1.0 - q, axis=1)
        return df.clip(lower=lower, upper=upper, axis=0)

    raise ValueError(f"未知去极值方法: {method}")


def fillna_cross_section(
    factor_df: pd.DataFrame,
    method: Literal["none", "median", "zero"] = "none",
) -> pd.DataFrame:
    if method == "none":
        return factor_df.copy()
    if method == "zero":
        return factor_df.fillna(0.0)
    if method == "median":
        med = factor_df.median(axis=1)
        return factor_df.T.fillna(med).T
    raise ValueError(f"未知缺失值填充方法: {method}")


def neutralize_cross_section(
    factor_df: pd.DataFrame,
    market_cap: Optional[pd.DataFrame] = None,
    industry_map: Optional[Dict[str, str]] = None,
    use_market_cap: bool = False,
    use_industry: bool = False,
) -> pd.DataFrame:
    """
    横截面 OLS 中性化：将因子对 log(市值) 及行业哑变量做最小二乘回归，输出残差。
    当单日有效样本不足以支撑回归自由度时，保留原值不强行拟合。
    """
    if not use_market_cap and not use_industry:
        return factor_df.copy()

    cols = list(factor_df.columns)
    out = pd.DataFrame(np.nan, index=factor_df.index, columns=cols, dtype=float)

    ind_dummies: Optional[np.ndarray] = None
    if use_industry and industry_map:
        ind_series = pd.Series([industry_map.get(c, "未分类") for c in cols], index=cols)
        if ind_series.nunique() > 1:
            ind_dummies = pd.get_dummies(ind_series, drop_first=True, dtype=float).to_numpy()

    log_mcap: Optional[pd.DataFrame] = None
    if use_market_cap and market_cap is not None:
        aligned_mc = market_cap.reindex(index=factor_df.index, columns=cols).astype(float)
        log_mcap = np.log(aligned_mc.where(aligned_mc > 0))

    for ts in factor_df.index:
        y = factor_df.loc[ts].to_numpy(dtype=float)
        valid = np.isfinite(y)
        design_cols = [np.ones(len(cols), dtype=float)]

        if log_mcap is not None:
            mc_row = log_mcap.loc[ts].to_numpy(dtype=float)
            valid = valid & np.isfinite(mc_row)
            design_cols.append(mc_row)

        if ind_dummies is not None:
            design_cols.append(ind_dummies)

        if len(design_cols) == 1:
            # 既没有可用市值也没有多行业差异，跳过回归直接透传
            out.loc[ts] = y
            continue

        X_full = np.column_stack(design_cols)
        n_valid = int(valid.sum())
        if n_valid <= X_full.shape[1] + 1:
            out.loc[ts] = y
            continue

        X = X_full[valid]
        y_v = y[valid]
        beta, *_ = np.linalg.lstsq(X, y_v, rcond=None)
        resid = y_v - X @ beta

        res_row = np.full(len(cols), np.nan, dtype=float)
        res_row[valid] = resid
        out.loc[ts] = res_row

    return out


def standardize_cross_section(
    factor_df: pd.DataFrame,
    method: Literal["none", "zscore", "rank"] = "zscore",
) -> pd.DataFrame:
    if method == "none":
        return factor_df.copy()
    if method == "zscore":
        mean = factor_df.mean(axis=1)
        std = factor_df.std(axis=1).replace(0.0, np.nan)
        return factor_df.sub(mean, axis=0).div(std, axis=0)
    if method == "rank":
        # 均匀映射到 [-1, 1]
        return factor_df.rank(axis=1, pct=True) * 2.0 - 1.0
    raise ValueError(f"未知标准化方法: {method}")


def preprocess_factor(
    factor_df: pd.DataFrame,
    config: Optional[PreprocessConfig] = None,
    market_cap: Optional[pd.DataFrame] = None,
    industry_map: Optional[Dict[str, str]] = None,
) -> pd.DataFrame:
    """按配置顺序执行完整横截面预处理流水线"""
    cfg = config or PreprocessConfig()
    df = factor_df.astype(float).replace([np.inf, -np.inf], np.nan)
    df = winsorize_cross_section(df, method=cfg.winsorize_method, param=cfg.winsorize_param)
    df = fillna_cross_section(df, method=cfg.fillna_method)
    df = neutralize_cross_section(
        df,
        market_cap=market_cap,
        industry_map=industry_map,
        use_market_cap=cfg.neutralize_market_cap,
        use_industry=cfg.neutralize_industry,
    )
    df = standardize_cross_section(df, method=cfg.standardize_method)
    return df.replace([np.inf, -np.inf], np.nan)
