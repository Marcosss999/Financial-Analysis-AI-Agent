"""辩论在线调整量分析的纯统计部分自检：构造已知答案的样本，防止分析脚本本身写错。"""
import numpy as np

from experiments.debate_live_adjustment import classify, pick_dates, summarize

EDGES = [4.8, 6.3, 7.5]


def _rows(adj_fn, n_dates=3, n_tk=10, **extra):
    rows = []
    rng = np.random.default_rng(1)
    for d in range(n_dates):
        base = np.sort(rng.uniform(3, 9, n_tk))
        for i, b in enumerate(base):
            rows.append({"ticker": f"T{i}", "date": f"2026-07-{d + 1:02d}", "base": float(b),
                         "on": float(np.clip(b + adj_fn(d, i), 0, 10)), "bull": 6.0, "bear": 5.0, "rounds": 2,
                         "converged": True, "template_fallback": False, "degraded": [], **extra})
    return rows


def test_classify_rules():
    assert classify(0.05, 0.0, 1.0) == "inert"
    assert classify(0.5, 0.12, 0.99) == "capable"
    assert classify(0.1, 0.0, 0.95) == "capable"       # 排序相关低于 0.97 也算 capable
    assert classify(0.3, 0.07, 0.99) == "ambiguous"


def test_summarize_zero_adjustment_is_inert():
    s = summarize(_rows(lambda d, i: 0.0), EDGES, 0.8, drop_template=True)
    assert s["n_used"] == 30 and s["realized_flip_rate"] == 0.0
    assert s["adj"]["abs_max"] < 1e-9 and s["verdict"] == "inert"
    assert s["rank"]["share_dates_rank_identical"] == 1.0


def test_summarize_large_alternating_adjustment_is_capable():
    s = summarize(_rows(lambda d, i: 0.8 if i % 2 == 0 else -0.8), EDGES, 0.8, drop_template=True)
    assert s["share_at_cap"] > 0.5 and s["verdict"] == "capable"
    assert s["rank"]["mean_spearman_on_vs_off"] < 1.0


def test_summarize_excludes_template_fallback_and_degraded():
    rows = _rows(lambda d, i: 0.1)
    rows[0]["template_fallback"] = True
    rows[1]["degraded"] = ["bull_node"]
    rows[2]["error"] = "X"
    s = summarize(rows, EDGES, 0.8, drop_template=True)
    assert s["n_total"] == 30 and s["n_used"] == 27
    assert s["excluded"] == {"error": 1, "template_fallback": 1, "degraded": 1, "no_base": 0}
    # 离线对照不剔除模板样本(它本来就是模板)
    assert summarize(rows, EDGES, 0.8, drop_template=False)["n_used"] == 29


def test_pick_dates_evenly_spaced_and_respects_after_and_horizon():
    common = [f"2026-{m:02d}-{d:02d}" for m in range(1, 13) for d in range(1, 21)]   # 240 个升序日期
    ds = pick_dates(common, "2026-07-01", 5, 3)
    assert len(ds) == 5 and ds == sorted(ds) and ds[0] >= "2026-07-01"
    assert ds[-1] <= common[len(common) - 5]                                           # 给前向收益留出 horizon+1 根
