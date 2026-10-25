"""
实验二补充(二)：辩论“调整量”的在线测量 —— LLM 版辩论到底有没有能力改变结论？

只回答一个机制问题：LLM 在线时，辩论对基础分的调整(consensus - base)分布如何？它会改变评级档位、改变截面排序吗？
不评价“准不准”：收益只作记录，本脚本的报告不分析收益(样本太少，分析了也没有意义)。

设计：
- 样本：前 N 只股票 × M 个等间隔日期（默认 12 × 15 = 180 组），固定 technical_weight=1，只用点时 K 线(与实验二一致)。
- 每组只跑一次“辩论开启”：基础分 base_score 由确定性规则算出，与 LLM 无关，所以不需要再跑一次关闭辩论；调整量 = 共识分 - 基础分。
- 同一批样本用 --mode offline 再跑一遍(规则模板辩论，不调用 LLM)作对照；--mode analyze 读两份结果出对比报告。
- 如果 LLM 辩论失败退回规则模板(辩论文字里带“模板生成”)，或有节点降级，该样本从 LLM 统计中剔除并计数，避免把规则分当成 LLM 分。

【判读规则（运行前写定，不得事后调整）】
- inert(辩论实际上无力改变结论)：|调整| 的 90 分位 < 0.2 且 实际跨档比例 < 5%。
- capable(辩论有能力改变结论)：实际跨档比例 ≥ 10%，或 开/关截面排序的 Spearman 均值 < 0.97。
- 其余为 ambiguous，需要更大样本。
- inert → 没有理由期待辩论能改变收益，不必再花钱测收益；capable → 才值得做有统计功效、按分歧分层的收益实验。

用法(项目根目录，live 需要 .env 里配置 Key，产生 API 费用)：
    python -m experiments.debate_live_adjustment --mode live    --tickers-n 12 --dates-n 15 --after 2026-07-01
    python -m experiments.debate_live_adjustment --mode offline --tickers-n 12 --dates-n 15 --after 2026-07-01
    python -m experiments.debate_live_adjustment --mode analyze
先用 --dates-n 2 --tickers-n 3 试跑确认流程。可中断重跑：已完成的样本会跳过。
"""
import argparse
import asyncio
import json
import os
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from experiments.debate_mechanism_check import (adj_stats, flip_exposure, noise_scenario, rank_stats,
                                                realized_flip_rate)
from experiments.metrics import spearman

OUT_DIR = Path(__file__).resolve().parent
LIVE_FILE, OFFLINE_FILE = OUT_DIR / "debate_live_rows.jsonl", OUT_DIR / "debate_offline_rows.jsonl"


# ---------------------------------------------------------------- 纯统计(不依赖 app，便于单测)

def classify(adj_abs_p90: float, flip_rate: float, mean_rho: float) -> str:
    if flip_rate >= 0.10 or mean_rho < 0.97:
        return "capable"
    if adj_abs_p90 < 0.2 and flip_rate < 0.05:
        return "inert"
    return "ambiguous"


def summarize(rows: List[dict], edges: Sequence[float], m: float, drop_template: bool) -> dict:
    ok, excluded = [], {"error": 0, "template_fallback": 0, "degraded": 0, "no_base": 0}
    for r in rows:
        if r.get("error"):
            excluded["error"] += 1
        elif r.get("base") is None:
            excluded["no_base"] += 1
        elif drop_template and r.get("template_fallback"):
            excluded["template_fallback"] += 1
        elif drop_template and r.get("degraded"):
            excluded["degraded"] += 1
        else:
            ok.append(r)
    out = {"n_total": len(rows), "n_used": len(ok), "excluded": excluded}
    if len(ok) < 8:
        return out
    base = np.array([r["base"] for r in ok], dtype=float)
    on = np.array([r["on"] for r in ok], dtype=float)
    adj = on - base
    by_date: Dict[str, Dict[str, List[float]]] = {}
    for r in ok:
        d = by_date.setdefault(r["date"], {"off": [], "on": []})
        d["off"].append(r["base"])
        d["on"].append(r["on"])
    rk = rank_stats(by_date)
    flip = realized_flip_rate(base, on, edges)
    ast = adj_stats(adj)
    rho_adj_base = spearman(adj.tolist(), base.tolist()) if adj.std() > 0 else float("nan")
    bull = np.array([r["bull"] for r in ok if r.get("bull") is not None], dtype=float)
    bear = np.array([r["bear"] for r in ok if r.get("bear") is not None], dtype=float)
    out.update({
        "adj": ast,
        "share_at_cap": float((np.abs(adj) >= m - 0.02).mean()),
        "share_positive": float((adj > 0.005).mean()), "share_negative": float((adj < -0.005).mean()),
        "realized_flip_rate": flip,
        "worst_case_exposure": flip_exposure(base, edges, m),
        "rank": rk,
        "noise_scenario": noise_scenario(by_date, edges, m),
        "spearman_adj_vs_base": float(rho_adj_base),
        "bull_mean_sd": [float(bull.mean()), float(bull.std())] if len(bull) else None,
        "bear_mean_sd": [float(bear.mean()), float(bear.std())] if len(bear) else None,
        "mean_rounds": float(np.mean([r["rounds"] for r in ok if r.get("rounds") is not None])),
        "share_converged": float(np.mean([bool(r.get("converged")) for r in ok])),
        "verdict": classify(ast["abs_p90"], flip, rk.get("mean_spearman_on_vs_off", 1.0)),
    })
    return out


def compare_markdown(live: dict, offline: dict, meta: dict) -> str:
    def g(d, *ks, fmt="{:.3f}"):
        for k in ks:
            d = d.get(k) if isinstance(d, dict) else None
            if d is None:
                return "—"
        return fmt.format(d) if isinstance(d, (int, float)) else str(d)
    rows = [
        ("使用样本数", lambda d: g(d, "n_used", fmt="{:d}")),
        ("调整量均值", lambda d: g(d, "adj", "mean", fmt="{:+.3f}")),
        ("调整量标准差", lambda d: g(d, "adj", "sd")),
        ("|调整| 中位数", lambda d: g(d, "adj", "abs_p50")),
        ("|调整| 90 分位", lambda d: g(d, "adj", "abs_p90")),
        ("|调整| 最大", lambda d: g(d, "adj", "abs_max")),
        ("触及上限(±0.8)的比例", lambda d: g(d, "share_at_cap", fmt="{:.1%}")),
        ("上调 / 下调比例", lambda d: (g(d, "share_positive", fmt="{:.1%}") + " / " + g(d, "share_negative", fmt="{:.1%}"))),
        ("实际跨档比例", lambda d: g(d, "realized_flip_rate", fmt="{:.1%}")),
        ("开/关截面排序 Spearman 均值", lambda d: g(d, "rank", "mean_spearman_on_vs_off", fmt="{:.4f}")),
        ("调整量/基础分 截面离散度比", lambda d: g(d, "rank", "adj_sd_over_base_sd")),
        ("调整量与基础分的 Spearman", lambda d: g(d, "spearman_adj_vs_base", fmt="{:+.3f}")),
        ("平均辩论轮数 / 收敛比例", lambda d: g(d, "mean_rounds", fmt="{:.2f}") + " / " + g(d, "share_converged", fmt="{:.1%}")),
        ("按预设规则的判读", lambda d: g(d, "verdict", fmt="{}")),
    ]
    lines = ["# 辩论调整量：LLM 在线 vs 离线规则对照", "",
             f"样本设置：{meta.get('tickers_n')} 只 × {meta.get('dates_n')} 个日期，{meta.get('after')} 起，仅技术面。",
             f"LLM 样本剔除情况：{live.get('excluded')}", "",
             "| 指标 | LLM 在线 | 离线规则 |", "|---|---|---|"]
    for name, f in rows:
        lines.append(f"| {name} | {f(live)} | {f(offline)} |")
    nz = live.get("noise_scenario") or {}
    lines += ["", f"参照(情景 C，纯随机最大噪声)：跨档比例 {nz.get('flip_rate', float('nan')):.1%}，截面 Spearman {nz.get('mean_spearman_vs_base', float('nan')):.4f}。",
              "", "## 怎么读",
              "- 判读规则在运行前写定：inert = |调整| 90 分位 < 0.2 且跨档 < 5%；capable = 跨档 ≥ 10% 或 排序相关均值 < 0.97；其余 ambiguous。",
              "- 调整量与基础分的 Spearman 为正且大：辩论只是在放大已有分数，没有带来独立信息；接近 0：调整与基础分无关。",
              "- 本报告不分析收益；收益字段只是记录，留给后续有统计功效的实验。", ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- 运行部分

def _load_rows(path: Path) -> List[dict]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def pick_dates(common: List[str], after: str, n: int, horizon: int) -> List[str]:
    usable = [d for d in common[60:len(common) - (horizon + 1)] if d >= after]
    if len(usable) <= n:
        return usable
    idx = sorted(set(np.linspace(0, len(usable) - 1, n).round().astype(int).tolist()))
    return [usable[i] for i in idx]


async def run(args) -> None:
    os.environ["MEMORY_DB_PATH"] = ":memory:"
    if args.mode == "offline":
        os.environ["LLM_API_KEY"] = ""             # 必须在 import app.* 之前
    from app.core.llm_provider import llm_provider
    from experiments.data_loader import DEFAULT_UNIVERSE, fetch_history
    from experiments.debate_ablation import _run_state

    live = llm_provider.status()["mode"] == "live"
    if args.mode == "live" and not live:
        raise SystemExit("未检测到真实 LLM：请在 .env 配置 Key 后再运行 --mode live。")
    if args.mode == "offline" and live:
        raise SystemExit("offline 模式检测到 LLM 在线，已中止。")

    tickers = (args.tickers or DEFAULT_UNIVERSE)[:args.tickers_n]
    warm = (datetime.strptime(args.after, "%Y-%m-%d") - timedelta(days=150)).strftime("%Y-%m-%d")
    data = {c: fetch_history(c, start=warm, end=args.before) for c in tickers}
    data = {c: b for c, b in data.items() if len(b) >= 70}
    if not data:
        raise SystemExit("没有可用数据(experiments/data_cache 缺少 CSV)。")
    common = sorted(set.intersection(*[{b.date for b in bars} for bars in data.values()]))
    dates = pick_dates(common, args.after, args.dates_n, args.horizon)
    path = LIVE_FILE if args.mode == "live" else OFFLINE_FILE
    done = {(r["ticker"], r["date"]) for r in _load_rows(path) if not r.get("error")}
    todo = [(c, d) for d in dates for c in data if (c, d) not in done]
    print(f"[{args.mode}] 样本 {len(data)} 只 × {len(dates)} 个日期 = {len(data) * len(dates)} 组；已完成 {len(done)}，待跑 {len(todo)}")
    if args.mode == "live":
        print(f"预计 LLM 调用约 {len(todo) * 9} 次")

    sem, lock = asyncio.Semaphore(4), asyncio.Lock()

    async def one(c: str, d: str):
        async with sem:
            bars = data[c]
            t = {b.date: i for i, b in enumerate(bars)}[d]
            row = {"ticker": c, "date": d, "mode": args.mode}
            try:
                st = await _run_state(bars, c, t, True)
                texts = (st.get("bull_argument") or "") + (st.get("bear_argument") or "")
                row.update({"base": st.get("base_score"), "on": st["arbiter_verdict"].consensus_score,
                            "bull": st.get("bull_score"), "bear": st.get("bear_score"),
                            "rounds": st.get("current_debate_round"), "converged": st.get("is_debate_converged"),
                            "template_fallback": "模板生成" in texts, "degraded": list(st.get("degraded_nodes") or []),
                            "ret": bars[t + args.horizon].close / bars[t + 1].open - 1.0})   # 仅记录，报告不分析
            except Exception as e:                    # 单个样本失败不拖垮整批，记录后继续
                row["error"] = f"{type(e).__name__}: {e}"[:200]
            async with lock:
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
            return row

    n_done = 0
    for coro in asyncio.as_completed([one(c, d) for c, d in todo]):
        await coro
        n_done += 1
        if n_done % 10 == 0 or n_done == len(todo):
            print(f"  进度 {n_done}/{len(todo)}")
    meta = {"tickers_n": len(data), "dates_n": len(dates), "after": args.after}
    (OUT_DIR / "debate_live_meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    print(f"已写入 {path.name}。")


def analyze() -> None:
    from app.core.config import settings                       # 只读配置，不触发 LLM
    d = settings.decision
    edges, m = [d.BAND_NEUTRAL, d.BAND_OVERWEIGHT, d.BAND_STRONG_BUY], float(d.DEBATE_MAX_ADJUST)
    live_rows, off_rows = _load_rows(LIVE_FILE), _load_rows(OFFLINE_FILE)
    if not live_rows:
        raise SystemExit("没有 LLM 在线结果，请先运行 --mode live。")
    meta_p = OUT_DIR / "debate_live_meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    live_s = summarize(live_rows, edges, m, drop_template=True)
    off_s = summarize(off_rows, edges, m, drop_template=False)
    md = compare_markdown(live_s, off_s, meta)
    (OUT_DIR / "results_debate_live.md").write_text(md, encoding="utf-8")
    (OUT_DIR / "results_debate_live.json").write_text(json.dumps({"live": live_s, "offline": off_s, "meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(md)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["live", "offline", "analyze"], required=True)
    ap.add_argument("--tickers", nargs="*")
    ap.add_argument("--tickers-n", type=int, default=12)
    ap.add_argument("--dates-n", type=int, default=15)
    ap.add_argument("--after", default="2026-07-01")
    ap.add_argument("--before", default="2099-12-31")
    ap.add_argument("--horizon", type=int, default=3)
    a = ap.parse_args()
    if a.mode == "analyze":
        analyze()
    else:
        asyncio.run(run(a))


if __name__ == "__main__":
    main()
