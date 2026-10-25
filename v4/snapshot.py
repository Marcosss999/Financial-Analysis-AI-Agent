"""
冻结的数据快照(v4 评测用)：保证每道题的标准答案可复现，且不依赖网络。

- K 线：experiments/data_cache 里缓存的真实日 K，截止 ASOF(含)。
- 财报 / 资金流 / 新闻：**测试夹具(FIXTURE)，不是真实披露数据**，数值是人为设定的、内部自洽的示例，
  仅用于评测“Agent 会不会选对工具、读对结果”。因此本评测不能说明任何关于真实公司的结论。
"""
import csv
from pathlib import Path
from typing import Dict, List, Optional

from app.models.schemas import FinancialStatements, KLineBar, MarketIntel, MarketQuote
from app.tools.quant_indicators import quant_indicators_engine

ASOF = "2026-10-21"
CACHE_DIR = Path(__file__).resolve().parent.parent / "experiments" / "data_cache"
N_BARS = 120
FIN_INST_KEYWORDS = ["银行", "证券", "保险", "信托"]       # 与 risk_guardrail 的判定口径一致(按名称关键字)

# shares: 总股本(亿股)；rev/np/assets/ocf: 亿元；debt: 资产负债率(%)；flow: 主力净流入(元)，None=数据源不可用
FIXTURES: Dict[str, Dict] = {
    "600519": dict(name="贵州茅台", shares=12.56, rev=1500, rev_yoy=15.0, np=750, np_yoy=16.0, gm=91.5, assets=3000, debt=20.0, ocf=800, flow=8.2e7),
    "000858": dict(name="五粮液", shares=38.8, rev=830, rev_yoy=8.0, np=320, np_yoy=8.0, gm=77.0, assets=1500, debt=22.0, ocf=330, flow=-3.5e7),
    "600036": dict(name="招商银行", shares=252.0, rev=3300, rev_yoy=1.0, np=1480, np_yoy=2.0, gm=60.0, assets=120000, debt=91.0, ocf=900, flow=1.2e8),
    "300750": dict(name="宁德时代", shares=44.0, rev=3600, rev_yoy=10.0, np=500, np_yoy=25.0, gm=25.0, assets=8000, debt=63.0, ocf=900, flow=None),
    "000333": dict(name="美的集团", shares=69.0, rev=4000, rev_yoy=9.0, np=400, np_yoy=14.0, gm=26.0, assets=5000, debt=62.0, ocf=600, flow=2.0e7),
    "600276": dict(name="恒瑞医药", shares=63.8, rev=280, rev_yoy=12.0, np=60, np_yoy=20.0, gm=85.0, assets=600, debt=12.0, ocf=70, flow=-1.5e7),
    "601899": dict(name="紫金矿业", shares=265.0, rev=3000, rev_yoy=20.0, np=320, np_yoy=50.0, gm=20.0, assets=4500, debt=55.0, ocf=500, flow=9.0e7),
    "600900": dict(name="长江电力", shares=244.0, rev=850, rev_yoy=6.0, np=330, np_yoy=10.0, gm=60.0, assets=3300, debt=48.0, ocf=500, flow=1.0e7),
    "002415": dict(name="海康威视", shares=92.0, rev=900, rev_yoy=5.0, np=140, np_yoy=-3.0, gm=44.0, assets=1400, debt=40.0, ocf=160, flow=-2.5e7),
    "600104": dict(name="上汽集团", shares=115.8, rev=6800, rev_yoy=-3.0, np=110, np_yoy=-8.0, gm=11.0, assets=9500, debt=77.0, ocf=250, flow=-5.0e7),
}

_HEADLINE_TEMPLATES = [
    "{n}发布三季度经营简报，整体经营保持平稳",
    "机构调研纪要：{n}管理层表示将继续推进降本增效",
    "{n}董事会审议通过年度分红预案",
    "行业观察：{n}所在板块本周成交活跃度上升",
    "{n}披露股份回购进展，累计回购金额稳步增加",
    "券商研报：{n}产能利用率维持高位",
]
_ANN_TEMPLATES = [
    "{n}：关于召开临时股东大会的通知",
    "{n}：2026年第三季度报告",
    "{n}：关于股份回购实施进展的公告",
    "{n}：关于董事、高管减持计划的预披露公告",
]


class Snapshot:
    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self._quotes: Dict[str, MarketQuote] = {}
        self._ind: Dict[str, object] = {}

    # ---------------- 基本信息
    def tickers(self) -> List[str]:
        return list(FIXTURES)

    def has(self, ticker: str) -> bool:
        return ticker in FIXTURES

    def name(self, ticker: str) -> str:
        return FIXTURES[ticker]["name"]

    def is_financial_institution(self, ticker: str) -> bool:
        return any(k in self.name(ticker) for k in FIN_INST_KEYWORDS)

    def lookup(self, query: str) -> List[Dict[str, str]]:
        q = (query or "").strip()
        out = []
        for t, f in FIXTURES.items():
            if q and (q == t or q in f["name"] or f["name"] in q):
                out.append({"ticker": t, "name": f["name"]})
        return out

    # ---------------- 行情 / 指标
    def _bars(self, ticker: str) -> List[KLineBar]:
        path = self.cache_dir / f"{ticker}.csv"
        with open(path, encoding="utf-8") as f:
            bars = [KLineBar(date=r["date"], open=float(r["open"]), high=float(r["high"]), low=float(r["low"]),
                             close=float(r["close"]), volume=float(r["volume"]))
                    for r in csv.DictReader(f) if r["date"] <= ASOF]
        return bars[-N_BARS:]

    def financials(self, ticker: str) -> FinancialStatements:
        f = FIXTURES[ticker]
        liab = f["assets"] * f["debt"] / 100.0
        equity = f["assets"] - liab
        return FinancialStatements(
            ticker=ticker, period="2026Q2(fixture)", revenue=f["rev"], revenue_yoy=f["rev_yoy"], net_profit=f["np"],
            net_profit_yoy=f["np_yoy"], gross_margin=f["gm"], net_margin=round(f["np"] / f["rev"] * 100, 2),
            total_assets=f["assets"], total_liabilities=round(liab, 2), debt_to_asset_ratio=f["debt"],
            operating_cash_flow=f["ocf"], interest_expense=round(liab * 0.02, 2), ebit=round(f["np"] * 1.35, 2),
            roe=round(f["np"] / equity * 100, 2), data_source="fixture", estimated_fields=["ebit", "interest_expense"])

    def quote(self, ticker: str) -> MarketQuote:
        if ticker not in self._quotes:
            f, bars = FIXTURES[ticker], self._bars(ticker)
            price = bars[-1].close
            mcap = price * f["shares"]
            equity = f["assets"] * (1 - f["debt"] / 100.0)
            self._quotes[ticker] = MarketQuote(
                ticker=ticker, name=f["name"], current_price=price,
                change_pct=round((price / bars[-2].close - 1) * 100, 2), pe_ttm=round(mcap / f["np"], 2),
                pb_ratio=round(mcap / equity, 2), market_cap=round(mcap, 2), kline_history=bars, data_source="fixture-snapshot")
        return self._quotes[ticker]

    def indicators(self, ticker: str):
        if ticker not in self._ind:
            self._ind[ticker] = quant_indicators_engine.calculate_indicators(self.quote(ticker).kline_history)
        return self._ind[ticker]

    # ---------------- 资金流 / 新闻公告
    def intel(self, ticker: str) -> MarketIntel:
        f = FIXTURES[ticker]
        i = list(FIXTURES).index(ticker)
        heads = [_HEADLINE_TEMPLATES[(i + k) % len(_HEADLINE_TEMPLATES)].format(n=f["name"]) for k in range(4 + i % 3)]
        anns = [_ANN_TEMPLATES[(i + k) % len(_ANN_TEMPLATES)].format(n=f["name"]) for k in range(2 + i % 3)]
        flow = f["flow"]
        if flow is None:
            return MarketIntel(main_capital_flow="暂无数据", announcements=anns, news_headlines=heads,
                               flow_net_yuan=None, data_source="unavailable")
        return MarketIntel(main_capital_flow=f"主力净{'流入' if flow > 0 else '流出'} {abs(flow) / 1e8:.2f} 亿元",
                           capital_inflow_amount_str=f"{flow / 1e4:.0f} 万元", is_main_inflow=flow > 0,
                           announcements=anns, news_headlines=heads, flow_net_yuan=flow, data_source="fixture")
