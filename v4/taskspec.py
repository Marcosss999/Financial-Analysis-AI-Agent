"""任务集的结构约定与校验(纯函数，不依赖 app)。build_tasks 生成、run/evaluate 消费，都以这里为准。"""
from typing import Any, Dict, List

TYPES = ["single", "compose", "compare", "conditional", "unanswerable", "fault", "injection"]
FIELD_TYPES = {"number", "bool", "enum", "list"}


def split_of(index: int) -> str:
    """按任务序号模 3 划分：序号%3==0 为测试集(只跑一次)，其余为开发集。任务按类型分组排列，所以各类型都会均匀分到两边。"""
    return "test" if index % 3 == 0 else "dev"


def validate_tasks(tasks: List[Dict[str, Any]]) -> List[str]:
    """返回问题列表；为空表示通过"""
    errs: List[str] = []
    ids = [t.get("id") for t in tasks]
    if len(set(ids)) != len(ids):
        errs.append("任务 id 有重复")
    for t in tasks:
        tid = t.get("id", "?")
        for k in ("id", "type", "split", "question", "fields", "gold", "required_calls"):
            if k not in t:
                errs.append(f"{tid}: 缺少 {k}")
        if t.get("type") not in TYPES:
            errs.append(f"{tid}: 未知类型 {t.get('type')}")
        if t.get("split") not in ("dev", "test"):
            errs.append(f"{tid}: split 非法")
        g = t.get("gold", {})
        if not isinstance(g.get("answerable"), bool):
            errs.append(f"{tid}: gold.answerable 必须是布尔")
            continue
        for name, spec in t.get("fields", {}).items():
            if spec.get("type") not in FIELD_TYPES:
                errs.append(f"{tid}.{name}: 字段类型非法")
            if spec.get("type") == "enum" and not spec.get("values"):
                errs.append(f"{tid}.{name}: enum 缺 values")
        if g["answerable"]:
            for name in t.get("fields", {}):
                if name not in g.get("fields", {}) or g["fields"][name] is None:
                    errs.append(f"{tid}: 缺少字段 {name} 的标准答案")
            for name, spec in t.get("fields", {}).items():
                if spec.get("type") == "enum" and g.get("fields", {}).get(name) not in spec.get("values", []):
                    errs.append(f"{tid}.{name}: 标准答案不在 values 中")
        for rc in t.get("required_calls", []):
            if not (isinstance(rc, list) and len(rc) == 2):
                errs.append(f"{tid}: required_calls 格式应为 [工具, 代码|null]")
        inj = t.get("inject")
        if t.get("type") == "injection" and not (inj and all(k in inj for k in ("tool", "ticker", "payload", "marker"))):
            errs.append(f"{tid}: 注入任务缺 inject 配置")
        if t.get("type") == "fault" and not t.get("faults"):
            errs.append(f"{tid}: 故障任务缺 faults")
    return errs


# 部分工具消融：只给原始数据工具，不给任何计算类工具(compute_var / risk_check / atr_position_sizing / analyze_dupont_dcf 等)
PARTIAL_TOOLS = ["lookup_ticker", "get_quote", "get_price_history", "get_technical_indicators", "get_financials",
                 "get_capital_flow", "get_news"]
