"""
量化回测结果持久化存储 (Quant Backtest SQLite Store)

延续 `app/memory/store.py` 的轻量化风格：仅依赖标准库 `sqlite3`，写操作加锁保证单进程多线程安全。
支持 `:memory:` 内存库模式供自动化离线测试使用。
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

_SCHEMA = """
CREATE TABLE IF NOT EXISTS quant_backtest_runs (
    run_id TEXT PRIMARY KEY,
    factor_name TEXT NOT NULL,
    universe TEXT NOT NULL,
    frequency TEXT NOT NULL,
    start_date TEXT,
    end_date TEXT,
    created_at REAL NOT NULL,
    config_json TEXT NOT NULL,
    summary_json TEXT NOT NULL,
    detail_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_quant_runs_created ON quant_backtest_runs(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_quant_runs_factor ON quant_backtest_runs(factor_name, created_at DESC);
"""


class QuantStore:
    """量化回测任务与报告 SQLite 持久化层"""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def save_run(
        self,
        run_id: str,
        factor_name: str,
        universe: str,
        frequency: str,
        start_date: str,
        end_date: str,
        config: Dict[str, Any],
        summary: Dict[str, Any],
        detail: Dict[str, Any],
    ) -> None:
        now = time.time()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO quant_backtest_runs
                (run_id, factor_name, universe, frequency, start_date, end_date,
                 created_at, config_json, summary_json, detail_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    factor_name,
                    universe,
                    frequency,
                    start_date,
                    end_date,
                    now,
                    json.dumps(config, ensure_ascii=False),
                    json.dumps(summary, ensure_ascii=False),
                    json.dumps(detail, ensure_ascii=False),
                ),
            )
            self._conn.commit()

    def list_runs(self, limit: int = 20, factor_name: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if factor_name:
                rows = self._conn.execute(
                    """
                    SELECT run_id, factor_name, universe, frequency, start_date, end_date, created_at, summary_json
                    FROM quant_backtest_runs
                    WHERE factor_name = ?
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (factor_name, limit),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT run_id, factor_name, universe, frequency, start_date, end_date, created_at, summary_json
                    FROM quant_backtest_runs
                    ORDER BY created_at DESC
                    LIMIT ?
                    """,
                    (limit,),
                ).fetchall()

        out: List[Dict[str, Any]] = []
        for r in rows:
            out.append({
                "run_id": r["run_id"],
                "factor_name": r["factor_name"],
                "universe": r["universe"],
                "frequency": r["frequency"],
                "start_date": r["start_date"],
                "end_date": r["end_date"],
                "created_at": r["created_at"],
                "summary": json.loads(r["summary_json"]),
            })
        return out

    def get_run(self, run_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM quant_backtest_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return {
            "run_id": row["run_id"],
            "factor_name": row["factor_name"],
            "universe": row["universe"],
            "frequency": row["frequency"],
            "start_date": row["start_date"],
            "end_date": row["end_date"],
            "created_at": row["created_at"],
            "config": json.loads(row["config_json"]),
            "summary": json.loads(row["summary_json"]),
            "detail": json.loads(row["detail_json"]),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
