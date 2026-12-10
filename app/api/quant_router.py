"""
量化因子库与回测 API 路由模块 (Quant Factor Lab Router)

端点一览（挂载于 /finance/quant 与 /api/v1/finance/quant）：
1. GET  /finance/quant/factors              - 浏览内置因子库元数据（支持按风格/频率过滤）
2. GET  /finance/quant/universes            - 浏览内置 A 股股票池
3. POST /finance/quant/data/sync            - 批量同步历史行情至本地多频缓存
4. POST /finance/quant/backtest             - 运行单因子或多因子合成回测（落库可复盘）
5. GET  /finance/quant/backtests            - 查询历史回测记录列表
6. GET  /finance/quant/backtests/{run_id}   - 查看单次回测完整详情（IC 序列、分层净值曲线等）
7. POST /finance/quant/factors/correlation  - 计算多因子横截面相关性矩阵
8. POST /finance/quant/screen               - 按最新截面输出 Top-N 候选标的（可联动 Agent 深度研判）
"""

from __future__ import annotations

from typing import List, Optional

from fastapi import APIRouter, HTTPException, Query

from app.core.container import quant_service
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
    UniverseInfo,
)

router = APIRouter(prefix="/finance/quant", tags=["Quant Factor Lab"])


def _handle_quant_error(e: Exception) -> HTTPException:
    if isinstance(e, (KeyError, ValueError)):
        return HTTPException(status_code=400, detail=str(e))
    return HTTPException(status_code=500, detail=f"量化引擎执行失败: {e}")


@router.get("/factors", response_model=FactorListResponse)
async def list_factors(
    category: Optional[str] = Query(default=None, description="按因子风格过滤，如 reversal / volatility"),
    frequency: Optional[str] = Query(default=None, description="按频率过滤，如 1d / 5m"),
):
    """查询已注册的量化因子列表及元数据"""
    try:
        return quant_service.list_factors(category=category, frequency=frequency)
    except Exception as e:
        raise _handle_quant_error(e)


@router.get("/universes", response_model=List[UniverseInfo])
async def list_universes():
    """查询内置 A 股股票池"""
    return quant_service.list_universes()


@router.post("/data/sync", response_model=DataSyncResponse)
async def sync_market_data(req: DataSyncRequest):
    """批量拉取并缓存股票池历史行情（支持按频率分目录缓存）"""
    try:
        return await quant_service.sync_data_async(req)
    except Exception as e:
        raise _handle_quant_error(e)


@router.post("/backtest", response_model=FactorBacktestResponse)
async def run_factor_backtest(req: FactorBacktestRequest):
    """执行单因子或多因子合成回测，返回 IC 衰减、分层净值、换手与扣费绩效"""
    try:
        return await quant_service.run_backtest_async(req)
    except Exception as e:
        raise _handle_quant_error(e)


@router.get("/backtests", response_model=List[BacktestRunSummaryItem])
async def list_backtest_runs(
    limit: int = Query(default=20, ge=1, le=200),
    factor_name: Optional[str] = Query(default=None),
):
    """查询历史回测记录摘要列表"""
    return quant_service.list_runs(limit=limit, factor_name=factor_name)


@router.get("/backtests/{run_id}")
async def get_backtest_run(run_id: str):
    """按 run_id 复盘某次回测的完整配置、IC 序列与分层净值数据"""
    rec = quant_service.get_run(run_id)
    if rec is None:
        raise HTTPException(status_code=404, detail=f"未找到回测记录: {run_id}")
    return rec


@router.post("/factors/correlation", response_model=FactorCorrelationResponse)
async def factor_correlation(req: FactorCorrelationRequest):
    """计算多个因子的横截面平均相关性矩阵（排查共线性）"""
    try:
        return await quant_service.compute_correlation_async(req)
    except Exception as e:
        raise _handle_quant_error(e)


@router.post("/screen", response_model=FactorScreenResponse)
async def screen_stocks(req: FactorScreenRequest):
    """基于最新横截面因子打分筛选 Top-N 标的（可直接送入多 Agent 深度投研与模拟盘）"""
    try:
        return await quant_service.screen_async(req)
    except Exception as e:
        raise _handle_quant_error(e)
