"""
实验二补充：辩论“机制检查” —— 辩论的 ±0.8 调整，在设计上到底有没有能力改变结论？

不调用任何 LLM（运行时强制走离线规则引擎），不看收益，只回答三个机制问题：
  A. 最坏情况上界：有多少样本离评级档位线足够近，以至于 ±0.8 的调整“有可能”让评级跨档？
  B. 离线规则辩论的实际表现：调整量多大？实际跨档比例？截面排序(IC 只看排序)是否被改变？
  C. 纯噪声情景：即使辩论给出最大幅度的随机调整(均匀分布于 ±0.8)，跨档比例和排序变化是多少？
结论的用法：若 A、C 都很低，说明在该设置下辩论“无力”改变结论，先前 IC 无差异是设计所致，不必再花 LLM 费用测收益；
若 A 不低，说明辩论有改变结论的空间，值得做带 LLM 的后续实验。

局限(必须看)：
1. 离线模式下多空分数来自规则模板，LLM 在线时的真实调整分布未知，本检查只给出两个界(A 最坏、C 随机最大噪声)。
2. 与实验二一致，固定 technical_weight=1，只检查“技术面 + 辩论”；财报/资金流在历史上没有点时数据，无法检查其他维度。

用法(在项目根目录)：
    python -m experiments.debate_mechanism_check --after 2025-01-01 --dates-step 5
"""
import argparse
import asyncio
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from experiments.metrics import spearman


# ---------------------------------------------------------------- 纯统计函数(不依赖 app，便于单测)

def band_index(score: float, edges: Sequence[float]) -> int:
    """分数落在第几个评级档(≥ 的档线个数)"""
    return sum(1 for e in edges if score >= e)


def flip_exposure(base: Sequence[float], edges: Sequence[float], m: float) -> Dict[str, float]:
    """最坏情况上界：调整量取到 ±m 时，有多大比例的样本“可能”跨档(不是实际跨档)"""
    b = np.asarray(base, dtype=float)
    up = np.zeros(len(b), dtype=bool)
    down = np.zeros(len(b), dtype=bool)
    for e in edges:
        up |= (b < e) & (e - b <= m)          # 加上 +m 后能到达或越过档线
        down |= (b >= e) & (b - e < m)        # 减去 m 后会跌破档线
    return {"up_possible": float(up.mean()), "down_possible": float(down.mean()),
            "any_possible": float((up | down).mean())}


def realized_flip_rate(base: Sequence[float], after: Sequence[float], edges: Sequence[float]) -> float:
    return float(np.mean([band_index(a, edges) != band_index(b, edges) for a, b in zip(base, after)]))


def adj_stats(adj: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(adj, dtype=float)
    ab = np.abs(a)
    return {"mean": float(a.mean()), "sd": float(a.std()), "abs_p50": float(np.percentile(ab, 50)),
            "abs_p90": float(np.percentile(ab, 90)), "abs_max": float(ab.max()),
            "share_near_zero": float((ab < 0.005).mean())}


def rank_stats(rows: Dict[str, Dict[str, List[float]]]) -> Dict[str, float]:
    """逐日截面：关闭辩论的分数 vs 开启辩论的分数，排序有多接近。IC 只看排序，排序不变则 IC 必然不变。"""
    rhos, sd_base, sd_adj = [], [], []
    for r in rows.values():
        if len(r["off"]) < 8:
            continue
        b, o = np.asarray(r["off"], dtype=float), np.asarray(r["on"], dtype=float)
        rho = spearman(b.tolist(), o.tolist())
        if not np.isnan(rho):
            rhos.append(rho)
        sd_base.append(float(b.std()))
        sd_adj.append(float((o - b).std()))
    if not rhos:
        return {"n_dates": 0}
    mb, ma = float(np.mean(sd_base)), float(np.mean(sd_adj))
    return {"n_dates": len(rhos), "mean_spearman_on_vs_off": float(np.mean(rhos)), "min_spearman_on_vs_off": float(np.min(rhos)),
            "share_dates_rank_identical": float(np.mean([r >= 0.9999 for r in rhos])),
            "mean_cross_section_sd_base": mb, "mean_cross_section_sd_adj": ma,
            "adj_sd_over_base_sd": (ma / mb) if mb > 0 else float("nan")}


def noise_scenario(rows: Dict[str, Dict[str, List[float]]], edges: Sequence[float], m: float, seed: int = 0) -> Dict[str, float]:
    """情景 C：对关闭辩论的基础分加入均匀分布于 ±m 的随机调整(最大幅度的纯噪声)"""
    rng = np.random.default_rng(seed)
    flips, rhos = [], []
    for r in rows.values():
        b = np.asarray(r["off"], dtype=float)
        if len(b) < 8:
            continue
        o = np.clip(b + rng.uniform(-m, m, size=len(b)), 0.0, 10.0)
        flips.extend(band_index(x, edges) != band_index(y, edges) for x, y in zip(b, o))
        rho = spearman(b.tolist(), o.tolist())
        if not np.isnan(rho):
            rhos.append(rho)
    return {"flip_rate": float(np.mean(flips)) if flips else float("nan"),
            "mean_spearman_vs_base": float(np.mean(rhos)) if rhos else float("nan")}


def to_markdown(res: dict) -> str:
    a, b, c = res["A_worst_case_exposure"], res["B_offline_rule_debate"], res["C_max_random_noise"]
    rk, ad = b["rank"], b["adj"]
    return "\n".join([
        "# 辩论机制检查（离线规则引擎，不含 LLM）",
        "",
        f"样本：{res['n_samples']} 组（{res['n_tickers']} 只 × {res['n_dates']} 个日期），区间 {res['after']} 起，仅技术面（technical_weight=1）。",
        f"调整上限 ±{res['max_adjust']}，评级档线 {res['edges']}。",
        "",
        "## A. 最坏情况上界（调整量取满 ±上限时“有可能”跨档的样本比例）",
        f"- 可能上调跨档：{a['up_possible']:.1%}；可能下调跨档：{a['down_possible']:.1%}；两者任一：{a['any_possible']:.1%}",
        "",
        "## B. 离线规则辩论的实际表现",
        f"- 调整量：均值 {ad['mean']:+.3f}，标准差 {ad['sd']:.3f}，|调整| 中位数 {ad['abs_p50']:.3f}、90 分位 {ad['abs_p90']:.3f}、最大 {ad['abs_max']:.3f}；几乎为 0 的占 {ad['share_near_zero']:.1%}",
        f"- 实际跨档比例：{b['realized_flip_rate']:.1%}",
        f"- 截面排序（开 vs 关的 Spearman）：均值 {rk.get('mean_spearman_on_vs_off', float('nan')):.4f}，最小 {rk.get('min_spearman_on_vs_off', float('nan')):.4f}；排序完全不变的日期占 {rk.get('share_dates_rank_identical', float('nan')):.1%}",
        f"- 截面离散度：基础分标准差 {rk.get('mean_cross_section_sd_base', float('nan')):.3f}，调整量标准差 {rk.get('mean_cross_section_sd_adj', float('nan')):.3f}，比值 {rk.get('adj_sd_over_base_sd', float('nan')):.3f}",
        "",
        "## C. 纯噪声情景（调整量为均匀分布于 ±上限的随机数）",
        f"- 跨档比例：{c['flip_rate']:.1%}；与基础分的截面 Spearman 均值：{c['mean_spearman_vs_base']:.4f}",
        "",
        "## 怎么读",
        "- A 是上界，不是预测：实际跨档只会比它少。A、C 都低 → 辩论在该设置下无力改变结论，先前 IC 无差异是设计所致。",
        "- 排序不变 ⇒ IC 不变（IC 只看排序）。B 里排序相关接近 1 说明辩论几乎只是整体平移或小幅扰动。",
        "- 局限：LLM 在线时的真实调整分布未知，本检查只给出两个界；财报/资金流等维度在历史上没有点时数据，未检查。",
        "",
    ])


# ---------------------------------------------------------------- 运行部分(需要 app，强制离线)

async def run(args) -> dict:
    os.environ["LLM_API_KEY"] = ""                 # 必须在 import app.* 之前：保证走离线规则引擎，绝不调用 LLM
    os.environ["MEMORY_DB_PATH"] = ":memory:"
    from app.core.config import settings
    from app.core.llm_provider import llm_provider
    from experiments.data_loader import DEFAULT_UNIVERSE, fetch_history
    from experiments.debate_ablation import _score

    if llm_provider.status()["mode"] == "live":
        raise SystemExit("检测到 LLM 在线，已中止（本检查必须离线运行，避免产生费用）。")

    d = settings.decision
    edges = [d.BAND_NEUTRAL, d.BAND_OVERWEIGHT, d.BAND_STRONG_BUY]
    m = float(d.DEBATE_MAX_ADJUST)

    tickers = args.tickers or DEFAULT_UNIVERSE
    warm_start = (datetime.strptime(args.after, "%Y-%m-%d") - timedelta(days=150)).strftime("%Y-%m-%d")
    data = {c: fetch_history(c, start=warm_start, end=args.before) for c in tickers}
    data = {c: b for c, b in data.items() if len(b) >= 70}
    if not data:
        raise SystemExit("没有可用数据（experiments/data_cache 里缺少 CSV）。")
    common = sorted(set.intersection(*[{b.date for b in bars} for bars in data.values()]))
    dates = [x for x in common[60:] if x >= args.after][::args.dates_step]
    if args.max_dates:
        dates = dates[:args.max_dates]
    print(f"样本：{len(data)} 只 × {len(dates)} 个日期 = {len(data) * len(dates)} 组（每组离线运行 2 次，不调用 LLM）")

    sem = asyncio.Semaphore(4)

    async def one(c, bars, day):
        async with sem:
            t = {b.date: i for i, b in enumerate(bars)}[day]
            on, off = await asyncio.gather(_score(bars, c, t, True), _score(bars, c, t, False))
            return on, off

    rows: Dict[str, Dict[str, List[float]]] = {}
    for i, day in enumerate(dates, 1):
        res = await asyncio.gather(*[one(c, bars, day) for c, bars in data.items()])
        rows[day] = {"on": [r[0] for r in res], "off": [r[1] for r in res]}
        if i % 10 == 0 or i == len(dates):
            print(f"  进度 {i}/{len(dates)}")

    base = [x for r in rows.values() for x in r["off"]]
    on = [x for r in rows.values() for x in r["on"]]
    return {
        "n_samples": len(base), "n_tickers": len(data), "n_dates": len(dates), "after": args.after,
        "max_adjust": m, "edges": edges,
        "A_worst_case_exposure": flip_exposure(base, edges, m),
        "B_offline_rule_debate": {"adj": adj_stats(np.asarray(on) - np.asarray(base)),
                                  "realized_flip_rate": realized_flip_rate(base, on, edges),
                                  "rank": rank_stats(rows)},
        "C_max_random_noise": noise_scenario(rows, edges, m),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--after", default="2025-01-01")
    ap.add_argument("--before", default="2099-12-31")
    ap.add_argument("--dates-step", type=int, default=5)
    ap.add_argument("--max-dates", type=int, default=0, help="只取前 N 个日期(试跑用)，0 表示全部")
    ap.add_argument("--out", default="experiments/results_debate_mechanism")
    a = ap.parse_args()
    res = asyncio.run(run(a))
    Path(a.out + ".json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    Path(a.out + ".md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
