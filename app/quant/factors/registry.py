"""
因子注册中心 (Factor Registry)

通过 `@register_factor` 装饰器将因子类注册到全局注册表，
支持按名称实例化、按风格大类与频率过滤查询。
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Type

from app.quant.data.types import Frequency
from app.quant.factors.base import BaseFactor, FactorCategory, FactorMeta


class FactorRegistry:
    """因子类注册与检索容器"""

    def __init__(self) -> None:
        self._factors: Dict[str, Type[BaseFactor]] = {}

    def register(self, factor_cls: Type[BaseFactor]) -> Type[BaseFactor]:
        if not issubclass(factor_cls, BaseFactor):
            raise TypeError(f"{factor_cls} 必须继承 BaseFactor")
        meta = getattr(factor_cls, "meta", None)
        if not isinstance(meta, FactorMeta):
            raise ValueError(f"{factor_cls.__name__} 必须声明类属性 meta: FactorMeta")
        if meta.name in self._factors:
            raise ValueError(f"因子名 '{meta.name}' 已注册，请避免重复定义")
        self._factors[meta.name] = factor_cls
        return factor_cls

    def get_class(self, name: str) -> Type[BaseFactor]:
        key = name.strip()
        if key not in self._factors:
            available = ", ".join(sorted(self._factors))
            raise KeyError(f"未知因子 '{name}'，已注册因子: {available}")
        return self._factors[key]

    def create(self, name: str, **params: Any) -> BaseFactor:
        return self.get_class(name)(**params)

    def get_meta(self, name: str) -> FactorMeta:
        return self.get_class(name).meta

    def names(self) -> List[str]:
        return sorted(self._factors.keys())

    def list_meta(
        self,
        category: Optional[FactorCategory | str] = None,
        frequency: Optional[Frequency | str] = None,
    ) -> List[FactorMeta]:
        cat_filter = FactorCategory(category) if isinstance(category, str) else category
        freq_filter = Frequency.parse(frequency) if frequency is not None else None

        result: List[FactorMeta] = []
        for name in sorted(self._factors):
            meta = self._factors[name].meta
            if cat_filter is not None and meta.category != cat_filter:
                continue
            if freq_filter is not None and freq_filter not in meta.supported_frequencies:
                continue
            result.append(meta)
        return result

    def __contains__(self, name: str) -> bool:
        return name in self._factors

    def __len__(self) -> int:
        return len(self._factors)


# 全局默认因子注册表实例
factor_registry = FactorRegistry()


def register_factor(factor_cls: Type[BaseFactor]) -> Type[BaseFactor]:
    """装饰器：将因子类注册到全局 factor_registry"""
    return factor_registry.register(factor_cls)
