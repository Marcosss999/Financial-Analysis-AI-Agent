"""
因子抽象基类与元数据规范 (Factor Base & Metadata)

所有入库因子遵循统一契约：
- 输入：`MarketPanel`（对齐的 `DatetimeIndex × ticker` 面板，未来分钟聚合因子可通过 `panel.get_intraday(...)` 取子频数据）
- 输出：`pd.DataFrame`（与 `panel.dates` 和 `panel.tickers` 完全对齐，float64，`inf` 转为 `NaN`）
- 因果约束：计算第 `t` 行因子值时，严禁使用 `t+1` 及之后的任何数据（由单测强制校验）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import Enum
from typing import Any, ClassVar, Dict, List, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from app.quant.data.types import Frequency, MarketPanel


class FactorCategory(str, Enum):
    """量价因子风格与大类枚举"""

    REVERSAL = "reversal"                  # 反转风格
    MOMENTUM = "momentum"                  # 动量趋势风格
    VOLATILITY = "volatility"              # 波动率与高阶矩风格
    LIQUIDITY = "liquidity"                # 流动性与换手率风格
    PRICE_VOLUME = "price_volume"          # 量价配合与背离风格
    INTRADAY_PATTERN = "intraday_pattern"  # 日内结构与微观形态风格
    COMPOSITE = "composite"                # 多因子复合


class FactorMeta(BaseModel):
    """因子元数据契约（用于因子库检索、API 暴露、前端展示与参数校验）"""

    name: str = Field(description="全局唯一因子 ID，如 rev_5d")
    display_name: str = Field(description="中文展示名")
    category: FactorCategory = Field(description="因子风格大类")
    description: str = Field(description="经济学/行为金融逻辑与计算口径说明")
    direction: int = Field(
        default=1,
        description="因子方向：+1 表示因子值越大预期收益越高（内置因子默认已正向化处理）",
    )
    supported_frequencies: List[Frequency] = Field(
        default_factory=lambda: [Frequency.D1],
        description="支持的面板频率列表",
    )
    required_fields: List[str] = Field(
        default_factory=lambda: ["close"],
        description="计算所需的 MarketPanel 字段",
    )
    required_intraday_freq: Optional[Frequency] = Field(
        default=None,
        description="若为分钟聚合日频因子，声明所需子频（如 5m）；纯日频因子为 None",
    )
    lookback: int = Field(default=20, ge=1, description="最小历史回看窗口（bar 数）")
    default_params: Dict[str, Any] = Field(default_factory=dict, description="默认参数字典")
    version: str = Field(default="1.0.0", description="因子版本号")


class BaseFactor(ABC):
    """所有因子的统一抽象基类"""

    meta: ClassVar[FactorMeta]

    def __init__(self, **params: Any) -> None:
        merged = dict(self.meta.default_params)
        merged.update(params)
        self.params: Dict[str, Any] = merged

    def check_panel(self, panel: MarketPanel) -> None:
        if panel.frequency not in self.meta.supported_frequencies:
            supported = [f.value for f in self.meta.supported_frequencies]
            raise ValueError(
                f"因子 '{self.meta.name}' 不支持频率 {panel.frequency.value}，仅支持: {supported}"
            )
        missing = [f for f in self.meta.required_fields if not panel.has_field(f)]
        if missing:
            raise ValueError(f"因子 '{self.meta.name}' 缺少必需面板字段: {missing}")
        if self.meta.required_intraday_freq is not None:
            if panel.get_intraday(self.meta.required_intraday_freq) is None:
                raise ValueError(
                    f"因子 '{self.meta.name}' 需要附加 {self.meta.required_intraday_freq.value} 分钟面板"
                )

    def __call__(self, panel: MarketPanel) -> pd.DataFrame:
        self.check_panel(panel)
        raw = self.compute(panel)
        return self.validate_output(raw, panel)

    @abstractmethod
    def compute(self, panel: MarketPanel) -> pd.DataFrame:
        """子类实现具体因子矩阵计算（必须严格满足因果性，禁止使用未来数据）"""

    def validate_output(self, df: pd.DataFrame, panel: MarketPanel) -> pd.DataFrame:
        if not isinstance(df, pd.DataFrame):
            raise TypeError(f"因子 '{self.meta.name}' 必须返回 pd.DataFrame，实际为 {type(df)}")
        aligned = df.reindex(index=panel.dates, columns=panel.tickers).astype(float)
        return aligned.replace([np.inf, -np.inf], np.nan)
