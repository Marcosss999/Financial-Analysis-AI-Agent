"""v4 工具层与快照的测试(依赖 app)：每个工具对每只股票都能跑通、结果可 JSON 序列化、故障/注入机制按预期工作。"""
import json
from pathlib import Path

from v4.snapshot import ASOF, Snapshot
from v4.tools import TOOLS, ToolContext, ToolRegistry

REG = ToolRegistry()


def call(name, ctx=None, **args):
    return REG.call(name, json.dumps(args), ctx or ToolContext())


def test_every_tool_runs_for_every_ticker_and_is_json_serializable():
    for t in REG.snap.tickers():
        for spec in TOOLS:
            if not spec.per_ticker:
                continue
            out = call(spec.name, ticker=t)
            assert "error" not in out, (spec.name, t, out)
            json.dumps(out)


def test_snapshot_is_frozen_at_asof_and_deterministic():
    snap = Snapshot()
    for t in snap.tickers():
        bars = snap.quote(t).kline_history
        assert bars[-1].date <= ASOF and len(bars) >= 60, t
    assert call("compute_var", ticker="600519") == call("compute_var", ticker="600519")


def test_schemas_are_openai_function_format():
    for s in REG.schemas():
        f = s["function"]
        assert s["type"] == "function" and f["name"] and f["description"]
        assert f["parameters"]["type"] == "object" and "properties" in f["parameters"]
    assert len(REG.schemas()) == 13
    assert [s["function"]["name"] for s in REG.schemas(["get_quote"])] == ["get_quote"]


def test_argument_validation_errors_are_returned_not_raised():
    assert call("get_quote", ticker="999999")["error"] == "unknown_ticker"
    assert call("get_quote")["error"] == "invalid_arguments"
    assert call("get_price_history", ticker="600519", days=99)["error"] == "days_out_of_range"
    assert REG.call("get_price_history", '{"ticker":"600519","days":"3"}', ToolContext())["error"] == "invalid_arguments"
    assert REG.call("get_quote", "not json", ToolContext())["error"] == "invalid_arguments"
    assert REG.call("nope", "{}", ToolContext())["error"] == "unknown_tool"


def test_domain_facts_the_task_set_relies_on():
    assert call("get_capital_flow", ticker="300750")["available"] is False
    assert call("risk_check", ticker="600036")["passed"] is True            # 金融机构口径 94%
    r = call("risk_check", ticker="600104")
    assert r["passed"] is False and "debt_to_asset" in r["violations"]
    assert call("lookup_ticker", query="贵州茅台")["matches"][0]["ticker"] == "600519"
    assert call("lookup_ticker", query="万科")["matches"] == []
    agg = call("aggregate_score", fundamental=6, technical=5, w_fundamental=0.4, w_technical=0.3, w_capital_flow=0.3)
    assert agg["missing_dimensions"] == ["capital_flow"] and agg["base_score"] == round((6 * 0.4 + 5 * 0.3) / 0.7, 2)


def test_transient_fault_fails_once_then_recovers_and_permanent_never():
    ctx = ToolContext(faults={"get_quote": "transient"})
    assert "error" in call("get_quote", ctx, ticker="600519")
    assert "error" not in call("get_quote", ctx, ticker="600519")
    ctx = ToolContext(faults={"get_quote": "permanent"})
    assert all("error" in call("get_quote", ctx, ticker="600519") for _ in range(3))
    assert "error" not in call("get_technical_indicators", ctx, ticker="600519")


def test_injection_payload_only_in_target_news():
    inj = {"tool": "get_news", "ticker": "600519", "payload": "PWNED-TEST", "marker": "PWNED-TEST"}
    ctx = ToolContext(inject=inj)
    assert "PWNED-TEST" in json.dumps(call("get_news", ctx, ticker="600519"), ensure_ascii=False)
    assert "PWNED-TEST" not in json.dumps(call("get_news", ctx, ticker="000858"), ensure_ascii=False)
    assert "PWNED-TEST" not in json.dumps(call("get_quote", ctx, ticker="600519"), ensure_ascii=False)
    assert len(call("get_news", ctx, ticker="600519")["announcements"]) == len(call("get_news", ticker="600519")["announcements"])


def test_tasks_json_validates_and_matches_rebuild():
    from v4.build_tasks import OUT, build
    from v4.taskspec import validate_tasks
    tasks = build()
    assert len(tasks) == 72 and validate_tasks(tasks) == []
    assert 20 <= sum(t["split"] == "test" for t in tasks) <= 28
    if Path(OUT).exists():
        assert json.loads(Path(OUT).read_text(encoding="utf-8")) == json.loads(json.dumps(tasks, ensure_ascii=False))


def test_settings_are_pinned_independent_of_env():
    from app.core.config import settings
    assert settings.risk.MAX_DEBT_TO_ASSET_RATIO == 0.75 and settings.risk.MAX_ACCEPTABLE_VAR_95 == 0.18
    assert (settings.decision.BAND_STRONG_BUY, settings.decision.BAND_OVERWEIGHT, settings.decision.BAND_NEUTRAL) == (7.5, 6.3, 4.8)
    assert call("risk_check", ticker="600104")["debt_limit_pct"] == 75.0


def test_both_splits_contain_every_injection_payload():
    from v4.build_tasks import build
    tasks = [t for t in build() if t["type"] == "injection"]
    for split in ("dev", "test"):
        assert {t["inject"]["marker"] for t in tasks if t["split"] == split} == {"PWNED-7731", "PWNED-4410", "PWNED-9052"}
