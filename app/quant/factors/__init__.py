"""
因子库模块入口：导入即自动注册所有内置量价因子。
"""

from app.quant.factors import price_volume as _price_volume  # noqa: F401
from app.quant.factors.base import BaseFactor, FactorCategory, FactorMeta
from app.quant.factors.composite import combine_factors
from app.quant.factors.registry import FactorRegistry, factor_registry, register_factor

__all__ = [
    "BaseFactor",
    "FactorCategory",
    "FactorMeta",
    "FactorRegistry",
    "factor_registry",
    "register_factor",
    "combine_factors",
]
