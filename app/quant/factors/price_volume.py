"""
A 股量价因子库 (Price-Volume Factor Library)

覆盖量价因子的六大经典风格（全部严格因果、无未来函数，且统一正向化处理：因子值越大表示预期收益越高）：
1. 反转风格 (Reversal)        : rev_5d, rev_20d, ma_bias_20
2. 动量风格 (Momentum)        : mom_60d_skip5
3. 波动率与高阶矩 (Volatility): realized_vol_20, skew_20d, amplitude_20d
4. 流动性与换手 (Liquidity)   : turnover_vol_20, abnormal_vol_5_20, amihud_20d
5. 量价配合与背离 (PV Corr)   : pv_corr_20d
6. 日内结构形态 (Intraday)    : intraday_ret_20d

所有纯 bar 滚动因子同时支持日频 (1d) 与未来分钟频 (5m/15m/30m/60m)。
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from app.quant.data.types import Frequency, MarketPanel
from app.quant.factors.base import BaseFactor, FactorCategory, FactorMeta
from app.quant.factors.registry import register_factor

_ALL_BAR_FREQS = [
    Frequency.D1,
    Frequency.M60,
    Frequency.M30,
    Frequency.M15,
    Frequency.M5,
    Frequency.M1,
]


def _safe_div(num: pd.DataFrame, den: pd.DataFrame) -> pd.DataFrame:
    return num / den.replace(0.0, np.nan)


# ---------------------------------------------------------------------------
# 1. 反转风格 (Reversal)
# ---------------------------------------------------------------------------


@register_factor
class Reversal5DFactor(BaseFactor):
    meta = FactorMeta(
        name="rev_5d",
        display_name="5日短期反转",
        category=FactorCategory.REVERSAL,
        description="过去 N 期累计收益率取负（-ret_N），捕捉 A 股短期情绪过度反应后的均值回归效应。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=6,
        default_params={"window": 5},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        return -panel.close.pct_change(periods=w, fill_method=None)


@register_factor
class Reversal20DFactor(BaseFactor):
    meta = FactorMeta(
        name="rev_20d",
        display_name="20日月度反转",
        category=FactorCategory.REVERSAL,
        description="过去 20 个交易日累计收益率取负，刻画月度级别的超涨超跌均值回归。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=21,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        return -panel.close.pct_change(periods=w, fill_method=None)


@register_factor
class MABias20Factor(BaseFactor):
    meta = FactorMeta(
        name="ma_bias_20",
        display_name="20日均线乖离反转",
        category=FactorCategory.REVERSAL,
        description="收盘价相对 20 期均线偏离度取负（-(close/MA20 - 1)），价格大幅高于均线时提示回归压力。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=20,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        ma = panel.close.rolling(w, min_periods=w).mean()
        return -(_safe_div(panel.close, ma) - 1.0)


# ---------------------------------------------------------------------------
# 2. 动量风格 (Momentum)
# ---------------------------------------------------------------------------


@register_factor
class Momentum60Skip5Factor(BaseFactor):
    meta = FactorMeta(
        name="mom_60d_skip5",
        display_name="60日中线动量(剔除近5日)",
        category=FactorCategory.MOMENTUM,
        description="计算 t-60 至 t-5 区间收益率，剔除最近 5 期短期反转噪声，提取中期趋势延续性。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=61,
        default_params={"window": 60, "skip": 5},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        skip = int(self.params["skip"])
        if w <= skip:
            raise ValueError("window 必须大于 skip")
        return _safe_div(panel.close.shift(skip), panel.close.shift(w)) - 1.0


# ---------------------------------------------------------------------------
# 3. 波动率与高阶矩风格 (Volatility & Higher Moments)
# ---------------------------------------------------------------------------


@register_factor
class RealizedVol20Factor(BaseFactor):
    meta = FactorMeta(
        name="realized_vol_20",
        display_name="20日低波动率",
        category=FactorCategory.VOLATILITY,
        description="过去 20 期对数收益率标准差取负，捕捉跨市场稳健存在的低波动异象。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=21,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        return -panel.log_returns.rolling(w, min_periods=w).std()


@register_factor
class Skewness20DFactor(BaseFactor):
    meta = FactorMeta(
        name="skew_20d",
        display_name="20日低偏度(规避彩票效应)",
        category=FactorCategory.VOLATILITY,
        description="过去 20 期收益率偏度取负。高正偏度股票常具“彩票效应”被散户高估，长期跑输。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close"],
        lookback=21,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        return -panel.returns.rolling(w, min_periods=w).skew()


@register_factor
class Amplitude20DFactor(BaseFactor):
    meta = FactorMeta(
        name="amplitude_20d",
        display_name="20日低振幅",
        category=FactorCategory.VOLATILITY,
        description="过去 20 期日内振幅 (high - low) / prev_close 均值取负，刻画筹码稳定度与日内分歧度。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["high", "low", "close"],
        lookback=21,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        amp = _safe_div(panel.high - panel.low, panel.close.shift(1))
        return -amp.rolling(w, min_periods=w).mean()


# ---------------------------------------------------------------------------
# 4. 流动性与换手率风格 (Liquidity & Turnover)
# ---------------------------------------------------------------------------


@register_factor
class TurnoverVol20Factor(BaseFactor):
    meta = FactorMeta(
        name="turnover_vol_20",
        display_name="20日换手稳定性(低量能波动)",
        category=FactorCategory.LIQUIDITY,
        description="优先使用换手率滚动标准差取负（无换手率字段时自动回退为归一化成交量标准差），衡量资金关注度稳定性。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["volume"],
        lookback=20,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        if panel.has_field("turnover"):
            series = panel.turnover
            assert series is not None
            return -series.rolling(w, min_periods=w).std()
        vol_ma = panel.volume.rolling(w, min_periods=w).mean()
        norm_vol = _safe_div(panel.volume, vol_ma)
        return -norm_vol.rolling(w, min_periods=w).std()


@register_factor
class AbnormalVolumeFactor(BaseFactor):
    meta = FactorMeta(
        name="abnormal_vol_5_20",
        display_name="异常成交量反转(5日/20日)",
        category=FactorCategory.LIQUIDITY,
        description="-log(MA5_vol / MA20_vol)，捕捉短期放量拥挤后的回落与缩量企稳机会。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["volume"],
        lookback=20,
        default_params={"short_window": 5, "long_window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        sw = int(self.params["short_window"])
        lw = int(self.params["long_window"])
        short_ma = panel.volume.rolling(sw, min_periods=sw).mean()
        long_ma = panel.volume.rolling(lw, min_periods=lw).mean()
        ratio = _safe_div(short_ma, long_ma)
        return -np.log(ratio.where(ratio > 0))


@register_factor
class AmihudIlliquidity20Factor(BaseFactor):
    meta = FactorMeta(
        name="amihud_20d",
        display_name="20日Amihud非流动性",
        category=FactorCategory.LIQUIDITY,
        description="滚动均值 |ret| / amount（取对数平滑），衡量单位成交额引发的价格冲击，捕捉低流动性溢价。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close", "volume"],
        lookback=21,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        illiq = _safe_div(panel.returns.abs(), panel.amount) * 1e8
        mean_illiq = illiq.rolling(w, min_periods=w).mean()
        return np.log1p(mean_illiq.where(mean_illiq >= 0))


# ---------------------------------------------------------------------------
# 5. 量价配合与背离风格 (Price-Volume Correlation)
# ---------------------------------------------------------------------------


@register_factor
class PriceVolumeCorr20Factor(BaseFactor):
    meta = FactorMeta(
        name="pv_corr_20d",
        display_name="20日量价相关性反转",
        category=FactorCategory.PRICE_VOLUME,
        description="收盘价与成交量 20 期滚动相关系数取负。A 股中持续量价齐升往往伴随短期透支，量价背离更具反转特征。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["close", "volume"],
        lookback=20,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        # 按列对齐滚动相关系数，严格因果
        corr = panel.close.rolling(w, min_periods=w).corr(panel.volume)
        return -corr


# ---------------------------------------------------------------------------
# 6. 日内结构与微观形态风格 (Intraday Pattern)
# ---------------------------------------------------------------------------


@register_factor
class IntradayReturn20DFactor(BaseFactor):
    meta = FactorMeta(
        name="intraday_ret_20d",
        display_name="20日日内收益反转",
        category=FactorCategory.INTRADAY_PATTERN,
        description="日内收益率 (close / open - 1) 的 20 期均值取负，剥离隔夜跳空后单独捕捉盘中情绪反转。",
        direction=1,
        supported_frequencies=_ALL_BAR_FREQS,
        required_fields=["open", "close"],
        lookback=20,
        default_params={"window": 20},
    )

    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        w = int(self.params["window"])
        intraday_ret = _safe_div(panel.close, panel.open) - 1.0
        return -intraday_ret.rolling(w, min_periods=w).mean()
