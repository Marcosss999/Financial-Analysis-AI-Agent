"""
A 股股票池定义与交易规则辅助模块 (A-Share Universe Registry)

提供：
1. 内置股票池（含一级行业标签，便于行业中性化与分行业归因）。
2. A 股代码标准化与板块涨跌停幅度判定（主板 10% / 创业板与科创板 20% / 北交所 30%）。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional


@dataclass(frozen=True)
class UniverseSpec:
    name: str
    display_name: str
    description: str
    tickers: List[str]
    industry_map: Dict[str, str]


# 沪深 300 行业分散核心池（30 只高流动性代表标的，与 experiments/data_loader.py 对齐并补齐行业标签）
HS300_CORE_INDUSTRY: Dict[str, str] = {
    "600519": "食品饮料",
    "000858": "食品饮料",
    "000568": "食品饮料",
    "002304": "食品饮料",
    "600809": "食品饮料",
    "600887": "食品饮料",
    "603288": "食品饮料",
    "601318": "非银金融",
    "600030": "非银金融",
    "600036": "银行",
    "601166": "银行",
    "601398": "银行",
    "000333": "家用电器",
    "000651": "家用电器",
    "600276": "医药生物",
    "601899": "有色金属",
    "600900": "公用事业",
    "002415": "电子",
    "000725": "电子",
    "002475": "电子",
    "300750": "电力设备",
    "601012": "电力设备",
    "002594": "汽车",
    "600104": "汽车",
    "601888": "社会服务",
    "600309": "基础化工",
    "600028": "石油石化",
    "601088": "煤炭",
    "600585": "建筑材料",
    "601668": "建筑装饰",
}

DEMO_SMALL_TICKERS: List[str] = [
    "600519", "601318", "600036", "000333", "600276",
    "300750", "002594", "600900", "601899", "002415",
]

BUILTIN_UNIVERSES: Dict[str, UniverseSpec] = {
    "hs300_core": UniverseSpec(
        name="hs300_core",
        display_name="沪深300核心30股",
        description="覆盖消费、金融、科技、新能源、周期的 30 只沪深 300 高流动性代表股",
        tickers=list(HS300_CORE_INDUSTRY.keys()),
        industry_map=dict(HS300_CORE_INDUSTRY),
    ),
    "demo_small": UniverseSpec(
        name="demo_small",
        display_name="轻量演示10股池",
        description="用于快速验证因子逻辑与联调的 10 只代表股",
        tickers=list(DEMO_SMALL_TICKERS),
        industry_map={t: HS300_CORE_INDUSTRY[t] for t in DEMO_SMALL_TICKERS},
    ),
}


def normalize_a_share_ticker(code: str) -> str:
    """将 sh600519 / 600519.SH / 600519 统一为 6 位数字代码"""
    s = str(code).strip().upper()
    for prefix in ("SH", "SZ", "BJ"):
        if s.startswith(prefix) and len(s) > 2 and s[2:].isdigit():
            s = s[2:]
            break
    if "." in s:
        s = s.split(".", 1)[0]
    return s


def get_exchange_prefix(code: str) -> str:
    """根据 6 位 A 股代码推断交易所前缀 (sh / sz / bj)"""
    c = normalize_a_share_ticker(code)
    if c.startswith(("6", "9")):
        return "sh"
    if c.startswith(("4", "8", "92")):
        return "bj"
    return "sz"


def get_price_limit_pct(code: str) -> float:
    """
    返回 A 股常规涨跌停幅度（不含 ST 特殊标记）：
    - 创业板 (300/301) 与科创板 (688/689): 20%
    - 北交所 (4/8/92): 30%
    - 主板 (其他): 10%
    """
    c = normalize_a_share_ticker(code)
    if c.startswith(("300", "301", "688", "689")):
        return 0.20
    if c.startswith(("4", "8", "92")):
        return 0.30
    return 0.10


def get_universe(name: str) -> UniverseSpec:
    key = name.strip().lower()
    if key not in BUILTIN_UNIVERSES:
        available = ", ".join(sorted(BUILTIN_UNIVERSES))
        raise KeyError(f"未知股票池 '{name}'，内置可选: {available}")
    return BUILTIN_UNIVERSES[key]


def list_universes() -> List[UniverseSpec]:
    return list(BUILTIN_UNIVERSES.values())


def resolve_tickers(
    universe: Optional[str] = None,
    tickers: Optional[List[str]] = None,
) -> tuple[List[str], Dict[str, str], str]:
    """解析最终标的列表与行业映射"""
    if tickers:
        norm = [normalize_a_share_ticker(t) for t in tickers if str(t).strip()]
        seen = []
        for t in norm:
            if t not in seen:
                seen.append(t)
        ind_map = {t: HS300_CORE_INDUSTRY.get(t, "未分类") for t in seen}
        return seen, ind_map, "custom"

    spec = get_universe(universe or "hs300_core")
    return list(spec.tickers), dict(spec.industry_map), spec.name
