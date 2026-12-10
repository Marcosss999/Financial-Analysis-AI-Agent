"""
量化因子库与因子回测 API 数据契约 (Quant Schemas)
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

from app.quant.backtest.engine import BacktestConfig
from app.quant.factors.base import FactorMeta
from app.quant.preprocessing import PreprocessConfig


class UniverseInfo(BaseModel):
    name: str
    display_name: str
    description: str
    count: int
    tickers: List[str]


class FactorListResponse(BaseModel):
    total: int
    factors: List[FactorMeta]


class DataSyncRequest(BaseModel):
    universe: Optional[str] = Field(default="hs300_core", description="内置股票池名")
    tickers: Optional[List[str]] = Field(default=None, description="自定义股票列表（提供时覆盖 universe）")
    start_date: str = Field(default="2021-01-01", description="起始日期 YYYY-MM-DD")
    end_date: str = Field(default="2025-12-31", description="结束日期 YYYY-MM-DD")
    frequency: str = Field(default="1d", description="行情频率，默认 1d，预留 5m/15m 等")
    force_refresh: bool = Field(default=False, description="是否忽略本地缓存强制刷新")


class DataSyncResponse(BaseModel):
    universe: str
    frequency: str
    start_date: str
    end_date: str
    synced_tickers: int
    failed_tickers: List[str]
    bar_counts: Dict[str, int]


class FactorBacktestRequest(BaseModel):
    factor_name: Optional[str] = Field(default=None, description="单因子回测时的因子 ID，如 rev_5d")
    factor_params: Dict[str, Any] = Field(default_factory=dict, description="单因子自定义参数")
    composite_factors: Optional[Dict[str, float]] = Field(
        default=None,
        description="多因子合成回测：{因子ID: 权重}；提供时执行多因子合成回测",
    )
    universe: Optional[str] = Field(default="hs300_core", description="内置股票池")
    tickers: Optional[List[str]] = Field(default=None, description="自定义标的列表")
    start_date: str = Field(default="2021-01-01")
    end_date: str = Field(default="2025-12-31")
    frequency: str = Field(default="1d")
    use_synthetic: bool = Field(default=False, description="仅用于离线演示/自检：使用合成面板数据")
    synthetic_planted_signal: float = Field(default=0.0, ge=0.0, description="合成数据植入反转信号强度")
    config: BacktestConfig = Field(default_factory=BacktestConfig)
    persist: bool = Field(default=True, description="是否将回测结果写入 SQLite")


class BacktestRunSummaryItem(BaseModel):
    run_id: str
    factor_name: str
    universe: str
    frequency: str
    start_date: str
    end_date: str
    created_at: float
    summary: Dict[str, Any]


class FactorBacktestResponse(BaseModel):
    run_id: str
    factor_name: str
    universe: str
    frequency: str
    summary: Dict[str, Any]
    detail: Dict[str, Any]


class FactorCorrelationRequest(BaseModel):
    factor_names: List[str] = Field(min_length=2, description="参与相关性检验的因子 ID 列表")
    universe: Optional[str] = Field(default="hs300_core")
    tickers: Optional[List[str]] = Field(default=None)
    start_date: str = Field(default="2021-01-01")
    end_date: str = Field(default="2025-12-31")
    frequency: str = Field(default="1d")
    method: Literal["spearman", "pearson"] = Field(default="spearman")
    use_synthetic: bool = Field(default=False)


class FactorCorrelationResponse(BaseModel):
    factor_names: List[str]
    method: str
    matrix: Dict[str, Dict[str, Optional[float]]]


class FactorScreenRequest(BaseModel):
    factor_name: Optional[str] = Field(default=None, description="单因子选股 ID")
    factor_params: Dict[str, Any] = Field(default_factory=dict)
    composite_factors: Optional[Dict[str, float]] = Field(default=None, description="多因子合成权重")
    universe: Optional[str] = Field(default="hs300_core")
    tickers: Optional[List[str]] = Field(default=None)
    start_date: str = Field(default="2024-01-01")
    end_date: str = Field(default="2025-12-31")
    frequency: str = Field(default="1d")
    top_n: int = Field(default=10, ge=1, le=100)
    only_tradable: bool = Field(default=True)
    preprocess: PreprocessConfig = Field(default_factory=PreprocessConfig)
    use_synthetic: bool = Field(default=False)


class ScreenCandidateSchema(BaseModel):
    rank: int
    ticker: str
    industry: str
    score: float
    percentile: float
    latest_close: float
    ret_5bar_pct: Optional[float]
    tradable: bool
    as_of: str


class FactorScreenResponse(BaseModel):
    factor_name: str
    universe: str
    frequency: str
    as_of: Optional[str]
    candidates: List[ScreenCandidateSchema]
