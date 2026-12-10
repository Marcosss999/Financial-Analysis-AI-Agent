"""
量化数据层基础类型与面板契约 (Frequency & MarketPanel)

设计要点：
1. 统一以 `pandas.DataFrame`（index=DatetimeIndex, columns=ticker）表达横截面-时序面板，
   天然兼容 A 股日频 (1d) 与未来分钟频 (1m/5m/15m/30m/60m)。
2. 预留 `intraday_panels` 字段：未来实现“分钟线聚合日频因子（如聪明钱、日内偏度）”时，
   无需破坏现有 `BaseFactor.compute(panel)` 接口签名。
3. 提供 `slice_upto(ts)` 方法，用于严格截断未来数据做无未来函数（Look-ahead Bias）单测。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
import pandas as pd


class Frequency(str, Enum):
    """行情频率枚举（A 股每个交易日 240 分钟：09:30-11:30, 13:00-15:00）"""

    D1 = "1d"
    M60 = "60m"
    M30 = "30m"
    M15 = "15m"
    M5 = "5m"
    M1 = "1m"

    @property
    def is_intraday(self) -> bool:
        return self != Frequency.D1

    @property
    def bars_per_day(self) -> int:
        return {
            Frequency.D1: 1,
            Frequency.M60: 4,
            Frequency.M30: 8,
            Frequency.M15: 16,
            Frequency.M5: 48,
            Frequency.M1: 240,
        }[self]

    @property
    def periods_per_year(self) -> int:
        return 252 * self.bars_per_day

    @classmethod
    def parse(cls, value: Union[str, "Frequency"]) -> "Frequency":
        if isinstance(value, cls):
            return value
        normalized = str(value).strip().lower()
        for item in cls:
            if item.value == normalized:
                return item
        supported = ", ".join(item.value for item in cls)
        raise ValueError(f"不支持的频率 '{value}'，可选: {supported}")


REQUIRED_OHLCV_FIELDS = ("open", "high", "low", "close", "volume")
STANDARD_PANEL_FIELDS = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "turnover",
    "market_cap",
    "tradable",
)


@dataclass
class MarketPanel:
    """
    对齐后的多标的行情面板。

    所有 `fields` 中的 DataFrame 共享相同的：
    - index: 升序排列的 `pd.DatetimeIndex`
    - columns: 统一 6 位 A 股标的代码列表（str）
    """

    frequency: Frequency
    fields: Dict[str, pd.DataFrame]
    industry_map: Dict[str, str] = field(default_factory=dict)
    intraday_panels: Dict[Frequency, "MarketPanel"] = field(default_factory=dict)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.frequency = Frequency.parse(self.frequency)
        self.validate()

    def validate(self) -> None:
        missing = [f for f in REQUIRED_OHLCV_FIELDS if f not in self.fields]
        if missing:
            raise ValueError(f"MarketPanel 缺少必需字段: {missing}")

        ref = self.fields["close"]
        if not isinstance(ref.index, pd.DatetimeIndex):
            raise TypeError("MarketPanel 字段的 index 必须为 pd.DatetimeIndex")
        if not ref.index.is_monotonic_increasing:
            raise ValueError("MarketPanel 时间索引必须严格升序排列")

        for name, df in self.fields.items():
            if not df.index.equals(ref.index) or list(df.columns) != list(ref.columns):
                raise ValueError(f"字段 '{name}' 与 'close' 的时间轴或标的列未对齐")

    @property
    def dates(self) -> pd.DatetimeIndex:
        return self.fields["close"].index

    @property
    def tickers(self) -> List[str]:
        return list(self.fields["close"].columns)

    @property
    def shape(self) -> tuple[int, int]:
        return self.fields["close"].shape

    @property
    def open(self) -> pd.DataFrame:
        return self.fields["open"]

    @property
    def high(self) -> pd.DataFrame:
        return self.fields["high"]

    @property
    def low(self) -> pd.DataFrame:
        return self.fields["low"]

    @property
    def close(self) -> pd.DataFrame:
        return self.fields["close"]

    @property
    def volume(self) -> pd.DataFrame:
        return self.fields["volume"]

    @property
    def amount(self) -> pd.DataFrame:
        if "amount" in self.fields:
            return self.fields["amount"]
        return self.close * self.volume

    @property
    def turnover(self) -> Optional[pd.DataFrame]:
        return self.fields.get("turnover")

    @property
    def market_cap(self) -> Optional[pd.DataFrame]:
        return self.fields.get("market_cap")

    @property
    def tradable(self) -> pd.DataFrame:
        if "tradable" in self.fields:
            return self.fields["tradable"].astype(bool)
        return (self.volume > 0) & self.close.notna()

    @property
    def returns(self) -> pd.DataFrame:
        """相邻 bar 的收盘价简单收益率"""
        return self.close.pct_change(fill_method=None)

    @property
    def log_returns(self) -> pd.DataFrame:
        """相邻 bar 的收盘价对数收益率"""
        ratio = self.close / self.close.shift(1)
        return np.log(ratio.where(ratio > 0))

    def has_field(self, name: str) -> bool:
        return name in self.fields and not self.fields[name].isna().all().all()

    def get_intraday(self, freq: Frequency) -> Optional["MarketPanel"]:
        return self.intraday_panels.get(Frequency.parse(freq))

    def slice_upto(self, end_ts: Union[str, pd.Timestamp]) -> "MarketPanel":
        """严格截断到 end_ts（含）为止，不泄露任何后续数据。"""
        cutoff = pd.Timestamp(end_ts)
        sliced_fields = {k: df.loc[:cutoff].copy() for k, df in self.fields.items()}
        sliced_intraday = {
            f: sub.slice_upto(cutoff) for f, sub in self.intraday_panels.items()
        }
        return MarketPanel(
            frequency=self.frequency,
            fields=sliced_fields,
            industry_map=dict(self.industry_map),
            intraday_panels=sliced_intraday,
            metadata=dict(self.metadata),
        )

    def select_tickers(self, tickers: Sequence[str]) -> "MarketPanel":
        kept = [t for t in tickers if t in self.fields["close"].columns]
        if not kept:
            raise ValueError("所选标的不在当前面板中")
        sliced_fields = {k: df[kept].copy() for k, df in self.fields.items()}
        sliced_intraday = {
            f: sub.select_tickers(kept) for f, sub in self.intraday_panels.items()
        }
        return MarketPanel(
            frequency=self.frequency,
            fields=sliced_fields,
            industry_map={t: self.industry_map[t] for t in kept if t in self.industry_map},
            intraday_panels=sliced_intraday,
            metadata=dict(self.metadata),
        )
