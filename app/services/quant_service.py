"""
量化业务编排服务层 (Quant Service)

参照 `app/services/analysis_service.py` 的设计原则：
- 路由层只处理 HTTP 协议，核心编排集中在 Service 层，可完全脱离 FastAPI 进行单元测试。
- 提供异步封装（内部通过 `asyncio.to_thread` 执行 CPU/IO 密集的因子计算与回测），避免阻塞主事件循环。
"""

from __future__ import annotations

import asyncio
import uuid
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from app.models.quant_schemas import (
    BacktestRunSummaryItem,
    DataSyncRequest,
    DataSyncResponse,
    FactorBacktestRequest,
    FactorBacktestResponse,
    FactorCorrelationRequest,
    FactorCorrelationResponse,
    FactorListResponse,
    FactorScreenRequest,
    FactorScreenResponse,
    ScreenCandidateSchema,
    UniverseInfo,
)
from app.quant.backtest.engine import FactorBacktestEngine
from app.quant.backtest.metrics import compute_factor_correlation
from app.quant.data.panel_store import PanelStore
from app.quant.data.synthetic import make_synthetic_panel
from app.quant.data.types import Frequency, MarketPanel
from app.quant.data.universe import list_universes, resolve_tickers
from app.quant.factors.composite import combine_factors
from app.quant.factors.registry import FactorRegistry, factor_registry
from app.quant.screener import screen_latest
from app.quant.store import QuantStore


class QuantService:
    """因子库管理、行情同步、因子回测与截面选股编排服务"""

    def __init__(
        self,
        store: QuantStore,
        panel_store: Optional[PanelStore] = None,
        registry: Optional[FactorRegistry] = None,
        engine: Optional[FactorBacktestEngine] = None,
    ) -> None:
        self.store = store
        self.panel_store = panel_store or PanelStore()
        self.registry = registry or factor_registry
        self.engine = engine or FactorBacktestEngine()

    def list_factors(
        self, category: Optional[str] = None, frequency: Optional[str] = None
    ) -> FactorListResponse:
        metas = self.registry.list_meta(category=category, frequency=frequency)
        return FactorListResponse(total=len(metas), factors=metas)

    def list_universes(self) -> List[UniverseInfo]:
        return [
            UniverseInfo(
                name=u.name,
                display_name=u.display_name,
                description=u.description,
                count=len(u.tickers),
                tickers=u.tickers,
            )
            for u in list_universes()
        ]

    def sync_data(self, req: DataSyncRequest) -> DataSyncResponse:
        tickers, _, u_name = resolve_tickers(req.universe, req.tickers)
        freq = Frequency.parse(req.frequency)
        counts = self.panel_store.sync_universe(
            tickers=tickers,
            start=req.start_date,
            end=req.end_date,
            frequency=freq,
            force_refresh=req.force_refresh,
        )
        failed = [t for t, n in counts.items() if n == 0]
        return DataSyncResponse(
            universe=u_name,
            frequency=freq.value,
            start_date=req.start_date,
            end_date=req.end_date,
            synced_tickers=len(counts) - len(failed),
            failed_tickers=failed,
            bar_counts=counts,
        )

    def _load_panel(
        self,
        universe: Optional[str],
        tickers: Optional[List[str]],
        start_date: str,
        end_date: str,
        frequency: str,
        use_synthetic: bool = False,
        planted_signal: float = 0.0,
    ) -> Tuple[MarketPanel, str]:
        freq = Frequency.parse(frequency)
        if use_synthetic:
            panel = make_synthetic_panel(
                n_tickers=24,
                n_bars=320,
                seed=42,
                planted_signal=planted_signal,
                frequency=freq,
                start=start_date,
            )
            return panel, str(panel.metadata.get("universe_name", "synthetic"))

        resolved, ind_map, u_name = resolve_tickers(universe, tickers)
        panel = self.panel_store.load_panel(
            tickers=resolved,
            start=start_date,
            end=end_date,
            frequency=freq,
            industry_map=ind_map,
            universe_name=u_name,
        )
        return panel, u_name

    def _compute_target_factor(
        self,
        panel: MarketPanel,
        factor_name: Optional[str],
        factor_params: Dict[str, Any],
        composite_factors: Optional[Dict[str, float]],
    ) -> Tuple[str, pd.DataFrame]:
        if composite_factors:
            panels = {
                name: self.registry.create(name)(panel)
                for name in composite_factors
            }
            label = "composite(" + "+".join(sorted(composite_factors.keys())) + ")"
            return label, combine_factors(panels, weights=composite_factors, scale_method="zscore")

        if not factor_name:
            raise ValueError("必须提供 factor_name 或 composite_factors")
        factor = self.registry.create(factor_name, **factor_params)
        return factor.meta.name, factor(panel)

    def run_backtest(self, req: FactorBacktestRequest) -> FactorBacktestResponse:
        panel, u_name = self._load_panel(
            universe=req.universe,
            tickers=req.tickers,
            start_date=req.start_date,
            end_date=req.end_date,
            frequency=req.frequency,
            use_synthetic=req.use_synthetic,
            planted_signal=req.synthetic_planted_signal,
        )
        label, factor_df = self._compute_target_factor(
            panel, req.factor_name, req.factor_params, req.composite_factors
        )
        result = self.engine.run(factor_df=factor_df, panel=panel, config=req.config, factor_name=label)

        run_id = f"qbt_{uuid.uuid4().hex[:12]}"
        summary = result.to_summary_dict()
        detail = result.to_detail_dict()

        if req.persist:
            self.store.save_run(
                run_id=run_id,
                factor_name=label,
                universe=u_name,
                frequency=result.frequency,
                start_date=result.start_date,
                end_date=result.end_date,
                config=req.model_dump(mode="json"),
                summary=summary,
                detail=detail,
            )

        return FactorBacktestResponse(
            run_id=run_id,
            factor_name=label,
            universe=u_name,
            frequency=result.frequency,
            summary=summary,
            detail=detail,
        )

    def compute_correlation(self, req: FactorCorrelationRequest) -> FactorCorrelationResponse:
        panel, _ = self._load_panel(
            universe=req.universe,
            tickers=req.tickers,
            start_date=req.start_date,
            end_date=req.end_date,
            frequency=req.frequency,
            use_synthetic=req.use_synthetic,
        )
        panels = {name: self.registry.create(name)(panel) for name in req.factor_names}
        corr_df = compute_factor_correlation(panels, method=req.method)

        matrix: Dict[str, Dict[str, Optional[float]]] = {}
        for row_name in corr_df.index:
            matrix[row_name] = {}
            for col_name in corr_df.columns:
                val = float(corr_df.at[row_name, col_name])
                matrix[row_name][col_name] = None if (np.isnan(val) or np.isinf(val)) else round(val, 4)

        return FactorCorrelationResponse(
            factor_names=list(corr_df.index),
            method=req.method,
            matrix=matrix,
        )

    def screen(self, req: FactorScreenRequest) -> FactorScreenResponse:
        panel, u_name = self._load_panel(
            universe=req.universe,
            tickers=req.tickers,
            start_date=req.start_date,
            end_date=req.end_date,
            frequency=req.frequency,
            use_synthetic=req.use_synthetic,
        )
        label, factor_df = self._compute_target_factor(
            panel, req.factor_name, req.factor_params, req.composite_factors
        )
        candidates = screen_latest(
            factor_df=factor_df,
            panel=panel,
            top_n=req.top_n,
            preprocess=req.preprocess,
            only_tradable=req.only_tradable,
        )
        as_of = candidates[0].as_of if candidates else None
        return FactorScreenResponse(
            factor_name=label,
            universe=u_name,
            frequency=panel.frequency.value,
            as_of=as_of,
            candidates=[
                ScreenCandidateSchema(
                    rank=c.rank,
                    ticker=c.ticker,
                    industry=c.industry,
                    score=c.score,
                    percentile=c.percentile,
                    latest_close=c.latest_close,
                    ret_5bar_pct=c.ret_5bar_pct,
                    tradable=c.tradable,
                    as_of=c.as_of,
                )
                for c in candidates
            ],
        )

    def list_runs(self, limit: int = 20, factor_name: Optional[str] = None) -> List[BacktestRunSummaryItem]:
        rows = self.store.list_runs(limit=limit, factor_name=factor_name)
        return [BacktestRunSummaryItem(**r) for r in rows]

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_run(run_id)

    # --- Async wrappers for FastAPI routes (offload blocking pandas/IO to worker thread) ---

    async def sync_data_async(self, req: DataSyncRequest) -> DataSyncResponse:
        return await asyncio.to_thread(self.sync_data, req)

    async def run_backtest_async(self, req: FactorBacktestRequest) -> FactorBacktestResponse:
        return await asyncio.to_thread(self.run_backtest, req)

    async def compute_correlation_async(self, req: FactorCorrelationRequest) -> FactorCorrelationResponse:
        return await asyncio.to_thread(self.compute_correlation, req)

    async def screen_async(self, req: FactorScreenRequest) -> FactorScreenResponse:
        return await asyncio.to_thread(self.screen, req)
