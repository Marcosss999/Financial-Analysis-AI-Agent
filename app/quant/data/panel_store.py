"""
多频行情面板存储与加载器 (Multi-Frequency Panel Store & Bar Providers)

职责：
1. 定义 `BaseBarProvider` 抽象接口：当前内置 `AShareDailyProvider`（东财前复权日K为主、腾讯日K兜底），
   未来新增分钟频数据源（如 Tushare / AkShare / 本地 Parquet / 券商 QMT）只需注册对应频率的 Provider。
2. 按频率分目录缓存 (`data/quant_cache/{freq}/{ticker}.csv`)，支持离线复用与增量更新。
3. 将多只股票对齐拼装为 `MarketPanel`，自动计算 A 股 `tradable` 掩码（过滤停牌与一字涨跌停）。
4. 严守诚实数据原则：真实拉取失败绝不静默造假数据；合成数据需显式通过 `synthetic.py` 请求。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import requests

from app.core.config import settings
from app.quant.data.types import Frequency, MarketPanel
from app.quant.data.universe import (
    get_exchange_prefix,
    get_price_limit_pct,
    normalize_a_share_ticker,
)

logger = logging.getLogger(__name__)

BAR_COLUMNS = ["datetime", "open", "high", "low", "close", "volume", "amount", "turnover"]


class BaseBarProvider(ABC):
    """行情 K 线数据源抽象基类（支持按频率扩展日频 / 分钟频）"""

    @abstractmethod
    def supports(self, frequency: Frequency) -> bool:
        """是否支持指定频率"""

    @abstractmethod
    def fetch_bars(
        self,
        ticker: str,
        start: str,
        end: str,
        frequency: Frequency = Frequency.D1,
        timeout: float = 8.0,
    ) -> pd.DataFrame:
        """返回包含 BAR_COLUMNS 的升序 DataFrame，拉取失败返回空 DataFrame"""


class AShareDailyProvider(BaseBarProvider):
    """A 股前复权日线数据源（东方财富主源含成交额/换手率，腾讯前复权日K兜底）"""

    def supports(self, frequency: Frequency) -> bool:
        return frequency == Frequency.D1

    def fetch_bars(
        self,
        ticker: str,
        start: str,
        end: str,
        frequency: Frequency = Frequency.D1,
        timeout: float = 8.0,
    ) -> pd.DataFrame:
        if frequency != Frequency.D1:
            raise NotImplementedError(f"AShareDailyProvider 仅支持日频(1d)，不支持 {frequency.value}")

        code = normalize_a_share_ticker(ticker)
        df = self._fetch_eastmoney_daily(code, start, end, timeout=timeout)
        if df.empty:
            df = self._fetch_tencent_daily(code, start, end, timeout=timeout)
        return df

    def _fetch_eastmoney_daily(self, code: str, start: str, end: str, timeout: float) -> pd.DataFrame:
        secid = ("1." if get_exchange_prefix(code) == "sh" else "0.") + code
        # f51:日期 f52:开 f53:收 f54:高 f55:低 f56:成交量(手) f57:成交额(元) f61:换手率(%)
        url = (
            f"http://push2his.eastmoney.com/api/qt/stock/kline/get?secid={secid}"
            f"&fields1=f1,f2,f3,f4,f5,f6&fields2=f51,f52,f53,f54,f55,f56,f57,f61"
            f"&klt=101&fqt=1&beg={start.replace('-', '')}&end={end.replace('-', '')}"
        )
        try:
            resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
            if resp.status_code != 200:
                return pd.DataFrame(columns=BAR_COLUMNS)
            klines = (resp.json().get("data") or {}).get("klines") or []
            rows = []
            for line in klines:
                parts = line.split(",")
                if len(parts) >= 8:
                    rows.append({
                        "datetime": parts[0],
                        "open": float(parts[1]),
                        "close": float(parts[2]),
                        "high": float(parts[3]),
                        "low": float(parts[4]),
                        "volume": float(parts[5]),
                        "amount": float(parts[6]),
                        "turnover": float(parts[7]),
                    })
            return _normalize_bar_frame(pd.DataFrame(rows))
        except Exception as e:
            logger.debug("[QuantData] 东财日K拉取失败 %s: %s", code, e)
            return pd.DataFrame(columns=BAR_COLUMNS)

    def _fetch_tencent_daily(self, code: str, start: str, end: str, timeout: float) -> pd.DataFrame:
        sym = f"{get_exchange_prefix(code)}{code}"
        rows_by_date: Dict[str, dict] = {}
        cursor = end
        for _ in range(12):
            url = f"http://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param={sym},day,{start},{cursor},640,qfq"
            try:
                resp = requests.get(url, timeout=timeout, headers={"User-Agent": "Mozilla/5.0"})
                if resp.status_code != 200:
                    break
                node = (resp.json().get("data") or {}).get(sym, {})
                raw = node.get("qfqday") or node.get("day") or []
                if not raw:
                    break
                for b in raw:
                    if len(b) >= 6:
                        o, c, h, l, v = float(b[1]), float(b[2]), float(b[3]), float(b[4]), float(b[5])
                        rows_by_date[str(b[0])] = {
                            "datetime": str(b[0]),
                            "open": o,
                            "close": c,
                            "high": h,
                            "low": l,
                            "volume": v,
                            "amount": np.nan,
                            "turnover": np.nan,
                        }
                earliest = min(rows_by_date)
                if earliest <= start or len(raw) < 600:
                    break
                cursor = earliest
            except Exception as e:
                logger.debug("[QuantData] 腾讯日K拉取失败 %s: %s", code, e)
                break
        if not rows_by_date:
            return pd.DataFrame(columns=BAR_COLUMNS)
        return _normalize_bar_frame(pd.DataFrame(list(rows_by_date.values())))


def _normalize_bar_frame(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame(columns=BAR_COLUMNS)
    out = df.copy()
    for col in BAR_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    out["datetime"] = pd.to_datetime(out["datetime"])
    for col in BAR_COLUMNS[1:]:
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out = (
        out[BAR_COLUMNS]
        .dropna(subset=["datetime", "close"])
        .drop_duplicates(subset=["datetime"], keep="last")
        .sort_values("datetime")
        .reset_index(drop=True)
    )
    return out


class PanelStore:
    """
    本地多频行情缓存与横截面面板构建器。

    目录布局：
        {cache_dir}/{freq}/{ticker}.csv
    例如：
        data/quant_cache/1d/600519.csv
        data/quant_cache/5m/600519.csv   (未来分钟频直接落同结构目录)
    """

    def __init__(
        self,
        cache_dir: Optional[str | Path] = None,
        providers: Optional[List[BaseBarProvider]] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir or settings.quant_lab.CACHE_DIR)
        self.providers: List[BaseBarProvider] = providers if providers is not None else [AShareDailyProvider()]

    def register_provider(self, provider: BaseBarProvider) -> None:
        """动态注册新频率数据源（如未来接入 1m/5m 分钟线数据源）"""
        self.providers.insert(0, provider)

    def _cache_path(self, ticker: str, frequency: Frequency) -> Path:
        return self.cache_dir / frequency.value / f"{normalize_a_share_ticker(ticker)}.csv"

    def _provider_for(self, frequency: Frequency) -> Optional[BaseBarProvider]:
        for p in self.providers:
            if p.supports(frequency):
                return p
        return None

    def read_cached_bars(self, ticker: str, frequency: Frequency = Frequency.D1) -> pd.DataFrame:
        path = self._cache_path(ticker, frequency)
        if not path.exists():
            return pd.DataFrame(columns=BAR_COLUMNS)
        return _normalize_bar_frame(pd.read_csv(path))

    def write_cached_bars(self, ticker: str, df: pd.DataFrame, frequency: Frequency = Frequency.D1) -> Path:
        norm = _normalize_bar_frame(df)
        path = self._cache_path(ticker, frequency)
        path.parent.mkdir(parents=True, exist_ok=True)
        norm.to_csv(path, index=False)
        return path

    def load_ticker(
        self,
        ticker: str,
        start: str,
        end: str,
        frequency: Frequency = Frequency.D1,
        use_cache: bool = True,
        allow_fetch: bool = True,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        freq = Frequency.parse(frequency)
        start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
        cached = pd.DataFrame(columns=BAR_COLUMNS)

        if use_cache and not force_refresh:
            cached = self.read_cached_bars(ticker, freq)
            if not cached.empty:
                c_min, c_max = cached["datetime"].iloc[0], cached["datetime"].iloc[-1]
                # 缓存覆盖所求区间（留 7 天节假日宽容边界）
                if c_min <= start_ts + pd.Timedelta(days=10) and c_max >= end_ts - pd.Timedelta(days=7):
                    return cached[(cached["datetime"] >= start_ts) & (cached["datetime"] <= end_ts)].reset_index(drop=True)

        if allow_fetch:
            provider = self._provider_for(freq)
            if provider is not None:
                fetched = provider.fetch_bars(ticker, start, end, frequency=freq)
                if not fetched.empty:
                    merged_raw = fetched if cached.empty else pd.concat([cached, fetched], ignore_index=True)
                    merged = _normalize_bar_frame(merged_raw)
                    if use_cache:
                        self.write_cached_bars(ticker, merged, freq)
                    return merged[(merged["datetime"] >= start_ts) & (merged["datetime"] <= end_ts)].reset_index(drop=True)

        if not cached.empty:
            return cached[(cached["datetime"] >= start_ts) & (cached["datetime"] <= end_ts)].reset_index(drop=True)
        return pd.DataFrame(columns=BAR_COLUMNS)

    def sync_universe(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        frequency: Frequency = Frequency.D1,
        force_refresh: bool = False,
    ) -> Dict[str, int]:
        """批量同步股票池行情到本地缓存，返回 {ticker: 条数}"""
        freq = Frequency.parse(frequency)
        counts: Dict[str, int] = {}
        for t in tickers:
            code = normalize_a_share_ticker(t)
            df = self.load_ticker(
                code, start, end, frequency=freq, use_cache=True, allow_fetch=True, force_refresh=force_refresh
            )
            counts[code] = len(df)
        return counts

    def load_panel(
        self,
        tickers: Sequence[str],
        start: str,
        end: str,
        frequency: Frequency = Frequency.D1,
        industry_map: Optional[Dict[str, str]] = None,
        use_cache: bool = True,
        allow_fetch: bool = True,
        min_bars: int = 30,
        universe_name: str = "custom",
    ) -> MarketPanel:
        """
        加载并拼装对齐后的 `MarketPanel`。
        """
        freq = Frequency.parse(frequency)
        frames: Dict[str, pd.DataFrame] = {}
        for t in tickers:
            code = normalize_a_share_ticker(t)
            df = self.load_ticker(
                code, start, end, frequency=freq, use_cache=use_cache, allow_fetch=allow_fetch
            )
            if len(df) >= min_bars:
                frames[code] = df.set_index("datetime")

        if not frames:
            raise ValueError(
                f"未加载到任何有效 {freq.value} 行情数据（区间 {start}~{end}）。"
                f"请检查网络连接或先通过 sync_universe 缓存数据到 {self.cache_dir / freq.value}"
            )

        return build_panel_from_frames(
            frames=frames,
            frequency=freq,
            industry_map=industry_map or {},
            metadata={
                "data_source": "real_cache_or_live",
                "universe_name": universe_name,
                "start": start,
                "end": end,
            },
        )


def compute_a_share_tradable_mask(
    open_df: pd.DataFrame,
    high_df: pd.DataFrame,
    low_df: pd.DataFrame,
    close_df: pd.DataFrame,
    volume_df: pd.DataFrame,
    frequency: Frequency = Frequency.D1,
) -> pd.DataFrame:
    """
    计算 A 股可交易掩码：
    1. 停牌 / 缺失：close 为 NaN 或 volume <= 0 -> 不可交易。
    2. 一字涨跌停（仅在日频上近似检测）：high == low 且 |当日涨跌幅| >= 板块涨停幅度 - 0.2% -> 不可成交。
    """
    tradable = close_df.notna() & open_df.notna() & (volume_df > 0)
    if frequency == Frequency.D1:
        prev_close = close_df.shift(1)
        pct_chg = (close_df / prev_close - 1.0).abs()
        flat_bar = (high_df - low_df).abs() <= 1e-6
        limits = pd.Series(
            {col: get_price_limit_pct(col) - 0.002 for col in close_df.columns},
            index=close_df.columns,
        )
        one_word_limit = flat_bar & pct_chg.ge(limits, axis=1)
        tradable = tradable & (~one_word_limit.fillna(False))
    return tradable


def build_panel_from_frames(
    frames: Dict[str, pd.DataFrame],
    frequency: Frequency = Frequency.D1,
    industry_map: Optional[Dict[str, str]] = None,
    intraday_panels: Optional[Dict[Frequency, MarketPanel]] = None,
    metadata: Optional[Dict[str, object]] = None,
) -> MarketPanel:
    """将 `{ticker: DataFrame(index=DatetimeIndex, columns=OHLCV...)}` 拼装成对齐的 MarketPanel"""
    freq = Frequency.parse(frequency)
    tickers = list(frames.keys())
    all_index = pd.DatetimeIndex(sorted(set().union(*(df.index for df in frames.values()))))

    def _pivot(col: str) -> pd.DataFrame:
        series_map = {}
        for t in tickers:
            df = frames[t]
            if col in df.columns:
                series_map[t] = df[col].reindex(all_index).astype(float)
            else:
                series_map[t] = pd.Series(np.nan, index=all_index, dtype=float)
        return pd.DataFrame(series_map, index=all_index, columns=tickers)

    fields: Dict[str, pd.DataFrame] = {
        "open": _pivot("open"),
        "high": _pivot("high"),
        "low": _pivot("low"),
        "close": _pivot("close"),
        "volume": _pivot("volume"),
    }

    meta = dict(metadata or {})
    estimated: List[str] = list(meta.get("estimated_fields", []))

    amount_df = _pivot("amount")
    if amount_df.isna().all().all():
        amount_df = fields["close"] * fields["volume"]
        if "amount" not in estimated:
            estimated.append("amount")
    else:
        missing_amt = amount_df.isna() & fields["close"].notna() & fields["volume"].notna()
        if missing_amt.any().any():
            amount_df = amount_df.where(~missing_amt, fields["close"] * fields["volume"])
    fields["amount"] = amount_df

    turnover_df = _pivot("turnover")
    if not turnover_df.isna().all().all():
        fields["turnover"] = turnover_df

    mcap_df = _pivot("market_cap")
    if not mcap_df.isna().all().all():
        fields["market_cap"] = mcap_df

    fields["tradable"] = compute_a_share_tradable_mask(
        fields["open"], fields["high"], fields["low"], fields["close"], fields["volume"], frequency=freq
    )

    meta["estimated_fields"] = estimated
    return MarketPanel(
        frequency=freq,
        fields=fields,
        industry_map={t: (industry_map or {}).get(t, "未分类") for t in tickers},
        intraday_panels=dict(intraday_panels or {}),
        metadata=meta,
    )
