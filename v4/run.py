"""
v4 评测入口。
  python -m v4.build_tasks                                  # 先生成 tasks.json
  python -m v4.run --split dev --repeats 3                  # 开发集(可反复跑、可调 prompt)
  python -m v4.run --split dev --limit 4 --repeats 1 --tag smoke   # 冒烟：先确认 API/function calling 通
  python -m v4.run --split test --repeats 3                 # 测试集：只允许完整跑一次
  python -m v4.run --split dev --analyze                    # 只重新统计(不调 API)
轨迹存 v4/runs/<split>[_<tag>]_trajectories.jsonl，支持断点续跑；统计时由 evaluate_run 重新打分，
所以改判分逻辑不需要重跑。
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Set, Tuple

from v4.agent import AgentConfig, run_config
from v4.taskspec import PARTIAL_TOOLS
from v4.evaluate import evaluate_run, summarize_all, to_markdown

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
TASKS = HERE / "tasks.json"


def partial_tools() -> List[str]:
    return list(PARTIAL_TOOLS)


def make_configs(names: Optional[List[str]] = None) -> List[AgentConfig]:
    allc = [
        AgentConfig("no_tools", kind="no_tools"),
        AgentConfig("workflow", kind="workflow"),
        AgentConfig("agent_full", kind="agent", defense=False),
        AgentConfig("agent_defended", kind="agent", defense=True),
        AgentConfig("agent_partial", kind="agent", tools=partial_tools(), defense=False),
    ]
    if not names:
        return allc
    by = {c.name: c for c in allc}
    bad = [n for n in names if n not in by]
    if bad:
        raise SystemExit(f"未知配置 {bad}；可选 {list(by)}")
    return [by[n] for n in names]


def run_key(task_id: str, config: str, repeat: int) -> Tuple[str, str, int]:
    return (task_id, config, repeat)


def load_trajectories(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass                      # 中断时可能留下半行，跳过即可，该条会被重跑
    return out


def done_keys(trajs: List[Dict[str, Any]]) -> Set[Tuple[str, str, int]]:
    return {run_key(t["task_id"], t["config"], t.get("repeat", 0)) for t in trajs}


def pending(tasks: List[Dict], configs: List[AgentConfig], repeats: int, done: Set) -> List[Tuple[Dict, AgentConfig, int]]:
    return [(t, c, r) for r in range(repeats) for t in tasks for c in configs if run_key(t["id"], c.name, r) not in done]


def tag_path(split: str, tag: str, suffix: str) -> Path:
    name = split + (f"_{tag}" if tag else "")
    return RUNS / f"{name}_{suffix}"


def check_test_guard(split: str, tag: str, allow_rerun: bool) -> None:
    marker = tag_path(split, tag, "COMPLETED")
    if split == "test" and marker.exists() and not allow_rerun:
        raise SystemExit(f"测试集已经完整跑过一次({marker.name})。为保持“测试集只看一次”，拒绝重跑；"
                         f"若确需重跑请加 --allow-rerun-test，并在报告里如实说明。")


class ProviderLLM:
    """把项目的 llm_provider 适配成 agent.py 约定的接口 chat_with_tools(messages, tools, temperature)"""
    def __init__(self, provider):
        self.p = provider

    async def chat_with_tools(self, messages, tools=None, temperature=None):
        return await self.p.chat_with_tools(messages, tools=tools, temperature=temperature)


async def run_all(jobs: List[Tuple[Dict, AgentConfig, int]], registry, llm, ctx_factory: Callable[[Dict], Any],
                  out_path: Path, concurrency: int = 4, runner: Callable[..., Awaitable] = run_config,
                  progress: Optional[Callable[[int, int], None]] = None) -> int:
    """并发执行，每完成一条就追加写入 jsonl(崩溃/中断后可续跑)。返回完成条数。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sem, lock, n_done = asyncio.Semaphore(concurrency), asyncio.Lock(), 0

    async def one(task, cfg, rep):
        nonlocal n_done
        async with sem:
            traj = await runner(task, registry, llm, cfg, ctx_factory(task), rep)
        async with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(traj.to_json(), ensure_ascii=False) + "\n")
            n_done += 1
            if progress:
                progress(n_done, len(jobs))

    await asyncio.gather(*(one(*j) for j in jobs))
    return n_done


def analyze(tasks: Dict[str, Dict], trajs: List[Dict[str, Any]], meta: Dict[str, Any]):
    rows = [evaluate_run(tasks[t["task_id"]], t) for t in trajs if t["task_id"] in tasks]
    return rows, summarize_all(rows), to_markdown(rows, tasks, meta)


def load_tasks(split: str, limit: int = 0) -> List[Dict]:
    allt = json.loads(TASKS.read_text(encoding="utf-8"))
    sel = [t for t in allt if t["split"] == split]
    return sel[:limit] if limit else sel


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--configs", default="", help="逗号分隔，默认全部")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="只取前 N 题(冒烟用)")
    ap.add_argument("--tag", default="", help="输出文件后缀，冒烟请用 smoke，避免污染正式结果")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--analyze", action="store_true", help="只统计已有轨迹，不调用 API")
    ap.add_argument("--allow-rerun-test", action="store_true")
    a = ap.parse_args(argv)

    cfgs = make_configs([c for c in a.configs.split(",") if c])
    tasks = load_tasks(a.split, a.limit)
    traj_path = tag_path(a.split, a.tag, "trajectories.jsonl")

    if not a.analyze:
        check_test_guard(a.split, a.tag, a.allow_rerun_test)
        from app.core.llm_provider import llm_provider
        from v4.tools import ToolContext, ToolRegistry
        registry = ToolRegistry()
        jobs = pending(tasks, cfgs, a.repeats, done_keys(load_trajectories(traj_path)))
        print(f"split={a.split} 任务 {len(tasks)} 配置 {[c.name for c in cfgs]} 重复 {a.repeats}；待跑 {len(jobs)} 条")

        def ctx_factory(task):
            return ToolContext(faults=dict(task.get("faults", {})), inject=task.get("inject"))

        def prog(i, n):
            if i % 10 == 0 or i == n:
                print(f"  {i}/{n}", flush=True)

        asyncio.run(run_all(jobs, registry, ProviderLLM(llm_provider), ctx_factory, traj_path, a.concurrency, progress=prog))
        if a.split == "test" and not a.limit and not a.tag:
            tag_path(a.split, a.tag, "COMPLETED").write_text("done\n", encoding="utf-8")

    trajs = load_trajectories(traj_path)
    meta = {"split": a.split + (f"/{a.tag}" if a.tag else ""), "repeats": a.repeats}
    rows, summary, md = analyze({t["id"]: t for t in load_tasks(a.split)}, trajs, meta)
    out_md, out_json = tag_path(a.split, a.tag, "results.md"), tag_path(a.split, a.tag, "results.json")
    out_md.write_text(md, encoding="utf-8")
    out_json.write_text(json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    print(f"已写 {out_md} / {out_json}（轨迹 {len(trajs)} 条）")


if __name__ == "__main__":
    main()
