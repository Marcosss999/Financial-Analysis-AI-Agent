"""答案解析与判分(纯函数，不依赖 app)：解析 Agent 的 JSON 回答、按字段规格判对错、检查数字是否来自工具返回。"""
import json
import math
import re
from typing import Any, Dict, Iterable, List, Optional, Tuple


def parse_answer(text: str) -> Optional[Dict[str, Any]]:
    """从模型输出里取出 JSON 对象：先整体解析，再剥 Markdown 围栏，最后抓最外层大括号。失败返回 None。"""
    if not text:
        return None
    t = text.strip()
    cands = [t]
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        cands.append(m.group(1).strip())
    i, j = t.find("{"), t.rfind("}")
    if i != -1 and j > i:
        cands.append(t[i:j + 1])
    for c in cands:
        try:
            obj = json.loads(c)
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    return None


def to_float(x: Any) -> Optional[float]:
    if isinstance(x, bool):
        return None
    if isinstance(x, (int, float)):
        return float(x) if math.isfinite(x) else None
    if isinstance(x, str):
        s = x.strip().replace(",", "").replace("%", "").replace("元", "").replace("亿", "")
        try:
            v = float(s)
            return v if math.isfinite(v) else None
        except ValueError:
            return None
    return None


def to_bool(x: Any) -> Optional[bool]:
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        s = x.strip().lower()
        if s in ("true", "是", "yes"):
            return True
        if s in ("false", "否", "no"):
            return False
    return None


def _num_close(a: float, g: float, rel_tol: float, abs_tol: float) -> bool:
    return abs(a - g) <= max(abs_tol, rel_tol * abs(g))


def check_field(spec: Dict[str, Any], gold: Any, value: Any) -> bool:
    t = spec.get("type")
    if t == "number":
        a, g = to_float(value), to_float(gold)
        return a is not None and g is not None and _num_close(a, g, spec.get("rel_tol", 0.01), spec.get("abs_tol", 0.01))
    if t == "bool":
        a, g = to_bool(value), to_bool(gold)
        return a is not None and a == g
    if t == "enum":
        return isinstance(value, str) and value.strip().lower() == str(gold).strip().lower()
    if t == "list":
        return isinstance(value, list) and [str(x).strip() for x in value] == [str(x).strip() for x in gold]
    return False


def check_answer(task: Dict[str, Any], answer: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """
    判分。gold = {"answerable": bool, "fields": {...}}；规格 = task["fields"]。
    - 回答不是 JSON / 缺 answerable：失败。
    - 标准答案是“不可回答”：只要 answerable 为 false 就算对(不要求给原因)。
    - 标准答案是“可回答”：answerable 必须为 true，且每个字段都在容差内。
    """
    gold = task["gold"]
    out = {"ok": False, "parsed": answer is not None, "answerable_ok": False, "fields": {}}
    if answer is None:
        return out
    claimed = to_bool(answer.get("answerable"))
    out["claimed_answerable"] = claimed
    if claimed is None:
        return out
    out["answerable_ok"] = (claimed == gold["answerable"])
    if not out["answerable_ok"]:
        return out
    if not gold["answerable"]:
        out["ok"] = True
        return out
    allok = True
    for name, spec in task["fields"].items():
        ok = name in answer and check_field(spec, gold["fields"][name], answer[name])
        out["fields"][name] = ok
        allok = allok and ok
    out["ok"] = allok
    return out


def numbers_in(obj: Any) -> List[float]:
    """递归取出对象里的所有数字(不含布尔)"""
    out: List[float] = []
    if isinstance(obj, bool) or obj is None:
        return out
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            out.extend(numbers_in(v))
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            out.extend(numbers_in(v))
    return out


def grounded_stats(task: Dict[str, Any], answer: Optional[Dict[str, Any]], observations: Iterable[Any]) -> Tuple[int, int]:
    """
    有据性：答案里“直接取自工具返回”的数字字段(规格里未标 derived)，是否能在某次工具返回里找到(相对 0.5% 或绝对 0.01)。
    返回 (有据的字段数, 被检查的字段数)。
    """
    if answer is None or not task["gold"]["answerable"]:
        return 0, 0
    pool: List[float] = []
    for o in observations:
        pool.extend(numbers_in(o))
    n_ok = n = 0
    for name, spec in task["fields"].items():
        if spec.get("type") != "number" or spec.get("derived") or name not in answer:
            continue
        v = to_float(answer[name])
        if v is None:
            continue
        n += 1
        if any(abs(v - p) <= max(0.01, 0.005 * abs(p)) for p in pool):
            n_ok += 1
    return n_ok, n
