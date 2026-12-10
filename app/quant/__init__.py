"""
量化因子库与回测子系统 (Quant Factor Lab)

面向 A 股日频量价研发，预留分钟频量价扩展接口。
"""

from app.quant.backtest import (
    BacktestConfig,
    FactorBacktestEngine,
    FactorBacktestResult,
    compute_factor_correlation,
)
from app.quant.data import Frequency, MarketPanel, PanelStore, make_synthetic_panel
from app.quant.factors import (
    BaseFactor,
    FactorCategory,
    FactorMeta,
    FactorRegistry,
    combine_factors,
    factor_registry,
    register_factor,
)
from app.quant.preprocessing import PreprocessConfig, preprocess_factor
from app.quant.screener import ScreenCandidate, screen_latest
from app.quant.store import QuantStore

__all__ = [
    "Frequency",
    "MarketPanel",
    "PanelStore",
    "make_synthetic_panel",
    "BaseFactor",
    "FactorCategory",
    "FactorMeta",
    "FactorRegistry",
    "factor_registry",
    "register_factor",
    "combine_factors",
    "PreprocessConfig",
    "preprocess_factor",
    "BacktestConfig",
    "FactorBacktestEngine",
    "FactorBacktestResult",
    "compute_factor_correlation",
    "ScreenCandidate",
    "screen_latest",
    "QuantStore",
]
