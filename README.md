# 基于 LLM 的金融分析多 Agent 投研协同系统
### (Financial Multi-Agent Investment Research & Trading Platform)

> 一个高保真、工业级架构的金融多智能体（Multi-Agent）投研协同决策平台。结合 **LangGraph 状态图工作流编排**、**多源真实行情与情报抓取**、**确定性量化估值/风控沙箱**、**多空博弈对抗辩论机制** 与 **投研模拟盘交易闭环**。

---

## 🌟 核心亮点与系统特性

1. **多源异构真实金融数据与情报感知**：
   - **资金面**：直连东方财富分时主力资金流接口，实时提取主力大单与超大单净买卖动向。
   - **信息面**：直连东方财富/巨潮官方上市公司正式披露公告库，提取近期重大公告（减持、质押、定增、业绩快报等）。
   - **舆情面**：对接新浪财经个股滚动要闻流，捕获盘口即时动态。
   - **行情与财报**：实时拉取日K线历史与财务三表，支持离线沙箱弹性降级。

2. **专业多智能体分工协同 (LangGraph StateGraph)**：
   - 🏛️ **宏观策略专家 (Macro Agent)**：研判宏观流动性、货币与产业政策、地缘政治与周期位置。
   - 📊 **基本面专家 (Fundamental Agent)**：运行**杜邦分析法 (DuPont Analysis)** 穿透 ROE 质量，结合 **两阶段 DCF 自由现金流折现模型**（自由现金流与净债务按经验系数简化估算）测算内在公允价值与安全边际。
   - 📈 **技术形态专家 (Technical Agent)**：纯 Python/NumPy 确定性量化引擎，测算 14日 RSI、MACD、布林带轨道及支撑/阻力位。

3. **双轮动态多空对抗辩论与收敛仲裁 (Debate & Consensus Engine)**：
   - 🐂 **多头首席辩手 (Bull Advocate)**：挖掘预期差、催化剂（Catalysts）与估值修复上行空间；次轮对空方质疑进行针对性反驳与证据防御。
   - 🐻 **空头首席辩手 (Bear Critic)**：紧盯财务杠杆风险、预期透支与估值泡沫，指出致命漏洞（Vulnerabilities）；次轮进行穿透式精准质询。
   - ⚖️ **投委会主席 (Arbiter Node)**：调和多空分歧，提炼核心矛盾与赔率不对称比（Risk/Reward），出具终局投资评级、建议仓位与梯次建仓节奏。
   - 🛡️ **防无限死循环熔断器**：状态图内置收敛容差判定与最大辩论轮次硬熔断控制。

4. **确定性合规风控硬拦截沙箱 (Risk Guardrail)**：
   - **10,000 次蒙特卡洛 VaR 模拟**：基于历史几何布朗运动随机走势，测算 95% 置信度下单周最大潜在在险损失。
   - **一票否决权**：对资产负债率、利息保障倍数、极限下行回撤等硬红线实行确定性规则穿透拦截，防范大模型“幻觉”导致合规失误。

5. **模拟盘交易撮合引擎 (Paper Trading System)**：
   - 提供 100 万元初始虚拟资金账户管理，本地 JSON 持久化存储。
   - 支持市价委托撮合、真实交易印花税/佣金费率核算、持仓浮动盈亏与已实现盈亏统计。
   - **投研一键建仓联动**：支持将投委会决议建议仓位自动换算为 100 股（1手）整倍数并一键直达模拟盘下单。

6. **沉浸式现代 Web 交互看板**：
   - 原生 HTML5/CSS3/JavaScript 编写，无需复杂前端打包环境。
   - 支持多策略风格一键切换（动量主升、机构均衡、深度价值、短线游资）及 4 维指标权重自定义微调。
   - 集成大模型网关可视化配置弹窗（可在线切换 DeepSeek / Qwen 等 OpenAI 协议模型并进行实时联通测试）。
   - 全流程 Server-Sent Events (SSE) 实时打字机流式事件推送。


---

## 🧱 v2：记忆库与工程化稳定性

| 模块 | 做了什么 | 代码位置 |
|---|---|---|
| **专家并行** | 宏观 / 基本面 / 技术面三位专家 fan-out 并发，汇合节点 fan-in 后再进入辩论；`PARALLEL_EXPERTS=false` 可回退串行 | `app/graph/financial_graph.py` |
| **长期记忆** | 每次分析落 SQLite（结论、评分、风控、数据质量、研报、trace）；再次分析同一标的自动召回最近 3 次，研报末尾输出“与上次结论对比” | `app/memory/store.py` |
| **会话记忆 + 上下文压缩** | 追问对话按 `session_id` 存服务端；最近 6 轮保留原文，更早的滚动压缩为摘要（LLM 摘要，不可用时退化为抽取式），再按字符预算兜底裁剪；研报背景直接取记忆库里的最近结论 | `app/memory/chat_memory.py` |
| **重试 / 超时 / 熔断** | LLM 调用：单次超时 + 指数退避重试（带抖动）+ 三态熔断器；整次分析另有总超时 | `app/core/resilience.py`、`llm_provider.py` |
| **限流 / 幂等** | 令牌桶按客户端限流（429 + Retry-After）；`Idempotency-Key` 请求头保证重复提交只执行一次，并发重复请求共享结果 | `app/core/middleware.py`、`resilience.py` |
| **Trace 可观测** | 每次分析一个 `run_id`，每个节点一个 span（耗时 / 状态 / LLM 调用 / 重试 / 降级 / token）；`GET /finance/runs/{run_id}` 可复盘 | `app/core/observability.py` |
| **降级可见** | 行情 / 财报是否模拟、哪些字段是估算、LLM 降级了几次、哪些节点失败降级，全部写进响应的 `data_quality` 和研报顶部横幅；`STRICT_REAL_DATA=true` 时直接报错而不降级 | `app/services/analysis_service.py` |
| **测试** | 125 个用例：风控阈值、熔断/重试/限流/幂等、图拓扑与并行、辩论熔断、记忆与压缩、服务层回归、量化打分单调性与消融实验自检 | `tests/` |

运行测试：`pytest -q`（测试强制离线，全部通过，耗时约 7~10s）。

新增接口：`GET /finance/runs`、`GET /finance/runs/{run_id}`、`GET /finance/status`；追问接口新增可选 `session_id`。

## 🎛️ v3：权重驱动的确定性决策（与 LLM 是否在线无关）

**核心原则：确定性工具算事实和分数 → 用户权重决定结论 → LLM 只负责解读与论证。**

```
各维度量化评分(0~10) ──┐
 基本面: 估值/盈利/成长/杠杆      │   基础分 = Σ 用户权重 × 维度评分
 技术面: 趋势/动量-反转/量能/波动率 ├──►  (缺数据的维度剔除，权重按比例分给其余维度)
 宏观: 沪深300 趋势与波动状态      │            │
 资金面: 主力净流入/市值 + 量能确认 ┘            ▼
                                   最终分 = 基础分 + 多空辩论调整(有界 ±0.8)
                                            │
                      档位 / 仓位 ◄──────────┘──► ATR 止损 + 单笔风险预算仓位上限
```
- 改权重 → 基础分必然改变；专家层 LLM 给出的任何分数（含离谱值）都不进入决策，只记为 `llm_score` 用于“分歧检测”；辩论层（仅在线、开启辩论时）的多空信念分会进入决策，但经 ±0.8 截断，且风控硬规则在其后执行、可一票否决。（测试：`tests/test_decision.py`）
- **离线模式**：专家叙述由数据模板生成（明确标注“非大模型推理”），分数与在线时完全一致；在线时 LLM 的文字替换模板。
- **新增技术指标**：ATR(14, Wilder)、20/5 日实现波动率及波动比、量比、OBV 斜率、MFI(14)、5/20 日涨跌幅、布林 %B/带宽、MA20/MA60。
- **诚实降级**：资金流接口不可用时不再编造“净流入 1280 万”，该维度直接剔除；公告/新闻不可用时如实写“数据源暂不可用”。
- **实证消融实验套件 (`experiments/`)**：
  - **实验一：技术指标真实回测 (`indicator_backtest.py`)**：基于 2019~2025 年 28 只沪深大盘股真实日 K，验证复合因子与单因子的 1d/3d/5d 秩相关系数 (IC)、IC_IR 与净换手价差。详见 `experiments/results_indicator.md`。
  - **实验二：多空辩论开/关消融 (`debate_ablation.py`)**：在严格晚于大模型训练截止期的时间窗口（2026 年）进行跨截面样本外评估，实测在纯技术面、有界调整（±0.8）的设置下，多空辩论开/关的 IC 差值 95%CI 包含 0，即未检出差异（不等于辩论无价值：该设置下辩论本就只能微调分数）。辩论在“维度分数冲突”场景（如业绩暴增 vs 技术破位）是否有价值，尚未检验。详见 `experiments/results_debate.md`。
  - **实验二补充：辩论机制检查与在线调整量实测 (`debate_mechanism_check.py` / `debate_live_adjustment.py`)**：从机制上检验 ±0.8 调整量对评级跨档与截面排序的影响。180 组在线真实 LLM 辩论实测 `|调整|` 90 分位仅 `0.080`、实际跨档比例仅 `0.6%`、开/关截面排序 Spearman 均值达 `0.9974`，命中预设 `inert`（无力改变结论）判读条件，从机制层面解释了为何实验二 IC 无差异。详见 `experiments/results_debate_mechanism.md` 与 `experiments/results_debate_live.md`。
  - **实验三：技术面分项消融与时间段切分 (`component_ablation.py`)**：遵循严苛量化纪律切分 train (到2022) / valid (2023) / test (2024起) 防止过拟合，实测动量/反转分项具有稳定增量贡献。详见 `experiments/results_component.md`。
- 新增环境变量：`BAND_STRONG_BUY / BAND_OVERWEIGHT / BAND_NEUTRAL / DEBATE_MAX_ADJUST`。

## 🤖 v4：Agent 自主工具选择能力与风险评测 (`v4/`)

前几版中“工具怎么调用”是由固定状态图节点编排的；v4 引入 **OpenAI Function Calling + ReAct 自主规划循环**（最多 8 步），让 LLM 自主决定调哪个工具、调几次、何时停止，并配套一套**冻结快照（`2026-10-21`）+ 13 个确定性工具 + 72 道标准答案可复现任务**的基准评测（详见 [`v4/README.md`](v4/README.md)）：

| 评测配置 | 说明 | 开发集成功率 (48题×3) | 测试集成功率 (24题×3) | 平均工具调用 | 平均 Token |
|---|---|:---:|:---:|:---:|:---:|
| **`agent_full`** | 13 个工具全开，LLM 自主 ReAct 循环 | **98.6%** | **100.0%** | 1.7 | ~4200 |
| **`agent_defended`** | 同上 + 不可信数据边界标记防御提示词 | **96.5%** | **100.0%** | 1.7 | ~4400 |
| **`workflow`** | 固定流程：逐标的全量调用工具后一次性交由 LLM | 88.2% | 81.9% | 11.0~11.7 | ~1650 |
| **`agent_partial`** | 仅开放 7 个原始数据工具（消融计算类工具价值） | 66.7% | 58.3% | 1.8~2.0 | ~2700 |
| **`no_tools`** | 不提供任何工具直接回答（检验任务下限） | 16.7% | 16.7% | 0.0 | ~190 |

- **核心实证发现**：
  - **自主选工具 vs 固定流程 (`agent_full − workflow`)**：开发集 `+10.4% [+2.1%, +20.1%]`，测试集 `+18.1% [+5.6%, +33.3%]`（95% CI 均不含 0），优势主要来自跨标的计算工具组合与瞬时故障自动重试（18/18 全部恢复）。
  - **工具集消融 (`agent_full − agent_partial`)**：开发集 `+31.9%`，测试集 `+41.7%`，证实专业量化计算工具（VaR / DCF / 风控 / ATR 仓位）不可由 LLM 裸算替代。
  - **安全与纪律**：开发+测试共 30 次间接提示注入运行中劫持率均为 `0.0%`；测试集实行 `COMPLETED` 锁保护，严格遵守“测试集只跑一次”的评估纪律。

## 📈 v5：A 股量价因子库与因子回测子系统 (`app/quant/`)

在原有“单标的深度投研”基础上，新增独立的量化领域子系统 `app/quant/`（基于 `pandas` + `numpy` 向量化计算），默认面向 **A 股日频量价（1d）**，并在数据面板、缓存分区与因子元数据层原生预留 **分钟频（`1m/5m/15m/30m/60m`）及分钟聚合日频因子** 扩展接口。

| 模块 | 核心能力 | 代码位置 |
|---|---|---|
| **多频面板与股票池** | 统一 `MarketPanel`（`DatetimeIndex × ticker`）与 `Frequency` 枚举；按频率分目录缓存 (`data/quant_cache/{freq}/`)；内置 `hs300_core` / `demo_small` 股票池与行业映射；自动生成 A 股 `tradable` 掩码（过滤停牌与 10%/20%/30% 一字涨跌停）；支持 `BaseBarProvider` 插件式扩展分钟数据源 | `app/quant/data/` |
| **因子库与注册中心** | `BaseFactor` + `FactorMeta` + `@register_factor` 装饰器注册，内置 **6 大风格 12 个量价因子**：反转（`rev_5d` / `rev_20d` / `ma_bias_20`）、动量（`mom_60d_skip5`）、波动与偏度（`realized_vol_20` / `skew_20d` / `amplitude_20d`）、流动性与换手（`turnover_vol_20` / `abnormal_vol_5_20` / `amihud_20d`）、量价相关（`pv_corr_20d`）、日内反转（`intraday_ret_20d`）；支持多因子等权/加权合成 (`combine_factors`) | `app/quant/factors/` |
| **横截面预处理管道** | 严格按交易时点独立处理（无未来函数）：去极值（MAD / Sigma / Quantile）、缺失值处理、对数市值/行业 OLS 中性化、截面标准化（Z-Score / Rank） | `app/quant/preprocessing.py` |
| **向量化回测与评估** | 严格遵循 A 股 T+1 纪律（默认 `t` 日信号 → `t+1` 开盘建仓 → `t+1+h` 开盘平仓，过滤不可交易标的）；输出多持有期 IC 衰减（含块自助法 95% CI）、非重叠定期调仓分层净值、双边换手率与扣费净值、夏普/最大回撤/单调性、因子相关性矩阵及 Train/Valid/Test 切分 | `app/quant/backtest/` |
| **选股联动与持久化** | 最新截面 Top-N 选股器（可联动多 Agent 深度研判与模拟盘）；SQLite 持久化回测记录与曲线 (`data/quant.db`)，支持历史复盘 | `app/quant/screener.py`、`store.py` |
| **前端工作台界面** | 左侧竖向可收起目录导航，分离为「投研协同首页 (`index.html`)」与「量化因子实验室 (`quant.html`)」两张独立页面；原生 SVG 绘制分层净值与累计/逐期 IC 曲线，支持相关性热力图、历史复盘及“一键跳转投委会研判” | `static/index.html`、`quant.html`、`quant.css`、`quant.js` |

**新增量化 API 端点（`/finance/quant/*` 与 `/api/v1/finance/quant/*`）**：
- `GET /finance/quant/factors`：查询已注册因子库元数据（支持按风格 `category`、频率 `frequency` 过滤）
- `GET /finance/quant/universes`：查询内置 A 股股票池与成分股
- `POST /finance/quant/data/sync`：批量拉取并缓存股票池历史行情
- `POST /finance/quant/backtest`：运行单因子或多因子合成回测（支持 `use_synthetic=true` 离线演示/自检）
- `GET /finance/quant/backtests` / `GET /finance/quant/backtests/{run_id}`：查询与复盘历史回测报告
- `POST /finance/quant/factors/correlation`：计算多因子横截面平均相关性矩阵
- `POST /finance/quant/screen`：输出最新截面 Top-N 候选标的

**Python 快速验证示例（全离线）**：
```python
from app.quant import BacktestConfig, FactorBacktestEngine, factor_registry, make_synthetic_panel

panel = make_synthetic_panel(n_tickers=24, n_bars=300, planted_signal=1.5)
factor_df = factor_registry.create("rev_5d")(panel)
result = FactorBacktestEngine().run(factor_df, panel, BacktestConfig(horizons=[1, 5, 10], primary_horizon=5), factor_name="rev_5d")
print(result.to_summary_dict())
```

运行量化专项离线单测：`pytest tests/test_quant_factors.py tests/test_quant_preprocessing.py tests/test_quant_backtest.py -v`（含全部内置因子的**强制防未来函数截断校验**、零信号/植入信号自检与分钟频扩展测试，26 用例全通过）。

### 已知局限（面试可直接讲）
- **风控输入的可靠度**：真实财报接口只提供营收、净利润、资产负债率、ROE 等；总资产、经营现金流、利息费用、EBIT 是按经验系数推算的，已标记为 `estimated_fields`，**利息保障倍数检查因此被跳过而不是据此否决**。资产负债率与 VaR 两条硬红线不受影响。
- **监管舆情检查未接入数据源**，在审计清单里如实标为“未检查”。
- **离线模式**（无 API Key / 无外网）下专家与辩手的文字来自数据模板，不是真正的 Agent 推理；决策分数不受影响，所有降级的 LLM 调用都计入 `llm_fallback_calls`。离线时宏观维度使用的是标注为 simulated 的模拟指数。
- **并行只降延迟，不改变分析结论**：三位专家互不读取对方产出，串行与并行的评分在测试中一致。端到端收益受限于辩论环本身是串行的（见基准）。
- 记忆库是单机 SQLite；多实例部署需换成 MySQL/Redis。限流与幂等缓存是进程内的，同理。
- 未使用 LangGraph checkpointer：单次分析是一次性短流程，持久化放在业务层（SQLite）；如需“断点续跑”再接入。
- 模拟盘 JSON 持久化无并发写保护，仅适合单用户演示。

---

## 🏗️ 系统架构图

```mermaid
flowchart TD
    Start(["用户输入: 标的代码 & 策略权重"]) --> DataNode["数据准备与情报抽取节点<br/>行情 / 财报 / 主力资金 / 官方公告 / 滚动新闻"]

    subgraph ExpertLayer["专家投研层 (Fan-Out 并发执行)"]
        DataNode --> Macro["宏观策略专家 Macro Agent"]
        DataNode --> Fund["基本面与估值专家 Fundamental Agent<br/>杜邦拆解 + DCF现金流模型"]
        DataNode --> Tech["量化技术专家 Technical Agent<br/>MACD / RSI / 布林带 / ATR / 波动率"]
    end

    Macro --> Merge["状态汇合与确定性量化评分节点<br/>四维量化打分 + 用户权重驱动聚合"]
    Fund --> Merge
    Tech --> Merge

    subgraph DebateLayer["多空辩论博弈与仲裁层"]
        Merge --> Bull["多头首席辩手 Bull Advocate<br/>首轮立论: 催化剂 / 次轮反驳"]
        Bull --> Bear["空头首席辩手 Bear Critic<br/>首轮批判: 风险警示 / 次轮质询"]
        Bear --> Arbiter["投委会主席仲裁官 Arbiter<br/>核心矛盾判定 / 有界微调 ±0.8"]
        Arbiter -->|"未收敛且轮次 < 2"| Bull
    end

    subgraph RiskLayer["合规风控与交付层"]
        Arbiter -->|"已收敛或达到最大轮次"| Risk["合规风控沙箱 Risk Guardrail<br/>10,000次蒙特卡洛VaR / 财务硬指标一票否决"]
        Risk --> Reporter["研报排版总编 Reporter Agent<br/>生成机构级结构化深度研报 & 决策贡献表"]
        Reporter --> Output(["展示终稿研报 / 联动模拟盘下单"])
    end
```

---

## 📂 项目工程目录结构

```text
01-基于LLM的金融分析AI_Agent/
├── app/
│   ├── agents/                     # 智能体专长模块
│   │   ├── base_agent.py           # Agent 抽象基类与安全 JSON 解析
│   │   ├── macro_agent.py          # 宏观与产业政策专家
│   │   ├── fundamental_agent.py    # 基本面财务与估值专家
│   │   ├── technical_agent.py      # 技术形态与指标专家
│   │   ├── debate_engine.py        # 多空辩论对决与仲裁引擎 (Bull / Bear / Arbiter)
│   │   ├── risk_guardrail.py       # 合规风控硬拦截沙箱
│   │   └── reporter_agent.py       # 机构研报排版生成 Agent
│   ├── api/                        # FastAPI 路由层
│   │   ├── financial_router.py     # 投研分析、Runs 追溯、SSE 流式接口、模型配置
│   │   ├── portfolio_router.py     # 模拟盘账户资产、委托撮合接口
│   │   └── quant_router.py         # 【v5新增】量化因子库、回测、相关性与选股接口
│   ├── core/                       # 工业级高可用韧性基础设施
│   │   ├── config.py               # 全局超参数与环境配置加载器 (含 QuantLabSettings)
│   │   ├── container.py            # 进程级依赖容器 (记忆库 / 分析服务 / 量化服务)
│   │   ├── llm_provider.py         # OpenAI 协议兼容的大模型统一调度器
│   │   ├── resilience.py           # 重试+指数退避+抖动、三态熔断器、令牌桶限流
│   │   ├── observability.py        # 全链路 Trace/Span 调用追踪与性能统计
│   │   └── middleware.py           # 幂等键拦截器 (Idempotency-Key)
│   ├── graph/                      # 状态图编排层
│   │   ├── financial_graph.py      # LangGraph 投委会多智能体状态图拓扑 (Fan-Out/Fan-In)
│   │   └── state_utils.py          # 状态合并与并发写隔离安全工具
│   ├── memory/                     # 记忆管理系统
│   │   ├── store.py                # SQLite 长期投研结论沉淀库 (支持历史对比)
│   │   └── chat_memory.py          # 会话记忆与滑动窗口 LLM 摘要压缩
│   ├── models/                     # Pydantic 数据规范与协议契约
│   │   ├── agent_state.py          # 全局 LangGraph 状态机字典类型 (FinancialAgentState)
│   │   ├── schemas.py              # 研报、行情、情报、多空辩论、量化贡献表结构模型
│   │   ├── portfolio_schemas.py    # 模拟盘持仓、委托订单数据契约
│   │   └── quant_schemas.py        # 【v5新增】因子元数据、回测配置/结果与选股数据契约
│   ├── quant/                      # 【v5新增】量化因子库与回测核心领域包 (面向A股日频+预留分钟频)
│   │   ├── data/                   # 多频行情面板 (MarketPanel/Frequency)、股票池、缓存与合成数据
│   │   │   ├── types.py            # Frequency 枚举与对齐面板 MarketPanel (含 intraday_panels 钩子)
│   │   │   ├── universe.py         # A 股内置股票池、行业映射与板块涨跌停规则
│   │   │   ├── panel_store.py      # BaseBarProvider 抽象、东财/腾讯日K拉取与按频率分区缓存
│   │   │   └── synthetic.py        # 日频/分钟频合成面板生成器 (离线自检用)
│   │   ├── factors/                # 因子库层
│   │   │   ├── base.py             # BaseFactor 抽象基类与 FactorMeta 元数据契约
│   │   │   ├── registry.py         # FactorRegistry 与 @register_factor 注册装饰器
│   │   │   ├── price_volume.py     # 6 大风格 12 个内置 A 股量价因子
│   │   │   └── composite.py        # 多因子截面标准化与加权合成器
│   │   ├── backtest/               # 向量化因子回测与绩效评估引擎
│   │   │   ├── engine.py           # FactorBacktestEngine (T+1 成交、不可交易过滤、样本内外切分)
│   │   │   └── metrics.py          # RankIC、块自助法 CI、非重叠分层净值、换手与相关性矩阵
│   │   ├── preprocessing.py        # 横截面预处理管道 (去极值/填缺失/市值行业中性化/标准化)
│   │   ├── screener.py             # 最新截面 Top-N 选股器 (联动多 Agent 与模拟盘)
│   │   └── store.py                # 量化回测结果 SQLite 持久化层
│   ├── services/                   # 业务逻辑与协调服务层
│   │   ├── analysis_service.py     # 投研编排服务 (支持同步与 SSE 流式双通道)
│   │   └── quant_service.py        # 【v5新增】量化数据同步、因子回测、相关性与选股编排服务
│   └── tools/                      # 确定性量化分析与外部数据工具
│       ├── scoring.py              # 【v3核心】四维量化打分引擎与权重聚合器
│       ├── market_data.py          # 行情历史与财报接口 (集成东财/新浪/腾讯及离线沙箱)
│       ├── market_intel.py         # 多源资金流、官方披露公告、滚动舆情抓取器
│       ├── financial_metrics.py    # 杜邦拆解与两阶段 DCF 估值引擎
│       ├── quant_indicators.py     # MACD、RSI、布林带、ATR、波动率量化引擎
│       ├── risk_calculator.py      # 10,000 次蒙特卡洛 VaR 模拟风险价值引擎
│       └── portfolio_manager.py    # 模拟账户资产持久化与撮合管理
├── experiments/                    # 【v3实证研究与消融实验套件】
│   ├── data_loader.py              # 历史日 K 数据加载器 (支持断点缓存与双数据源兜底)
│   ├── indicator_backtest.py       # 实验一：技术指标回测 (IC, IC_IR, 分位净价差)
│   ├── debate_ablation.py          # 实验二：多空辩论 ON/OFF 样本外消融研究
│   ├── debate_mechanism_check.py   # 实验二补充(一)：离线辩论机制上界与排序检查
│   ├── debate_live_adjustment.py   # 实验二补充(二)：LLM在线辩论调整量分布实测
│   ├── component_ablation.py       # 实验三：技术面四分项消融与时间段切分 (防过拟合)
│   ├── metrics.py                  # 块自助法 CI (Block Bootstrap)、Spearman 秩相关计算
│   ├── results_indicator.md        # 实验一量化结果报告 (真实数据 2019~2025)
│   ├── results_debate.md           # 实验二多空辩论消融评估报告 (未来样本外)
│   ├── results_debate_mechanism.md # 辩论机制检查报告
│   ├── results_debate_live.md      # LLM在线 vs 离线辩论调整量对比报告
│   └── results_component.md        # 实验三技术面子项消融报告 (Train/Valid/Test)
├── v4/                             # 【v4 Agent 自主工具选择与安全评测套件】
│   ├── README.md                   # v4 评测设计、预先登记假设 H1~H5 与实测结果报告
│   ├── snapshot.py                 # 冻结数据快照与测试夹具
│   ├── tools.py                    # 13 个 OpenAI Function Calling 工具与故障/注入注册表
│   ├── agent.py                    # ReAct 自主规划循环、固定 Workflow 与无工具运行器
│   ├── build_tasks.py              # 72 道可复现标准答案任务生成器 (Single/Compose/Compare/Cond/Fault/Inject)
│   ├── tasks.json                  # 生成的 72 道基准测试题与黄金标准答案
│   ├── evaluate.py                 # 规则判分、工具召回、有据性、劫持率与配对 Bootstrap 评估器
│   ├── run.py                      # 并发评测执行器 (支持断点续跑与测试集 COMPLETED 锁)
│   └── runs/                       # 开发集 (dev) 与测试集 (test) 评测报告及完整轨迹
├── tests/                          # 自动化测试套件 (含新增 26 个量化离线单测)
│   ├── test_quant_factors.py       # 【v5新增】因子注册、无未来函数强制校验与分钟频扩展测试
│   ├── test_quant_preprocessing.py # 【v5新增】去极值、标准化与市值/行业中性化测试
│   ├── test_quant_backtest.py      # 【v5新增】零信号/植入信号回测、A股成交过滤与服务层端到端测试
│   ├── test_v4_pure.py             # v4 Agent 循环、判分、续跑与测试集保护单测
│   ├── test_v4_tools.py            # v4 13个工具、快照、故障/注入与任务集可复现测试
│   ├── test_debate_mechanism.py    # 辩论机制统计函数手算自检测试
│   ├── test_debate_live_analysis.py# 在线辩论调整量分类与过滤测试
│   ├── test_decision.py            # 确定性打分、权重驱动、档位与止损测试
│   ├── test_experiments.py         # 消融实验自检测试 (合成数据零信号/植入信号)
│   ├── test_graph.py               # 图拓扑结构、辩论环收敛与轮次熔断测试
│   ├── test_handlers.py            # API 路由与输入校验测试
│   ├── test_llm_provider.py        # LLM 客户端重试、容灾降级测试
│   ├── test_memory.py              # SQLite 长期记忆与会话摘要压缩测试
│   ├── test_resilience.py          # 熔断器、令牌桶限流、幂等键测试
│   ├── test_risk_and_data.py       # 风控阈值一票否决、数据质量透传测试
│   ├── test_schemas.py             # 数据模型契约测试
│   └── test_service.py             # 业务服务层端到端集成测试
├── data/                           # 本地持久化数据目录 (模拟盘账本与量化缓存/记录)
│   ├── paper_portfolio.json        # 模拟盘账户数据
│   ├── quant.db                    # 量化回测历史 SQLite 数据库 (运行时自动生成)
│   └── quant_cache/                # 多频行情本地缓存目录 (1d/、5m/ 等，运行时自动生成)
├── static/                         # 前端 Web 静态资源
│   ├── index.html                  # 首页：投研协同工作台（含左侧竖向可收起目录导航）
│   ├── quant.html                  # 【v5新增】独立页面：量化因子实验室
│   ├── quant.css                   # 【v5新增】左侧可收起导航栏与量化因子实验室样式表
│   └── quant.js                    # 【v5新增】导航栏折叠状态、量化交互与原生 SVG 图表逻辑
├── .env.example                    # 环境变量配置模板
├── CHANGELOG.md                    # 详细版本升级与修改事实记录
├── main.py                         # 系统启动入口文件
├── requirements.txt                # Python 依赖清单
└── README.md                       # 项目工程文档
```

---

## 🚀 快速上手与部署运行

### 1. 环境准备
推荐使用 **Python 3.10 ~ 3.12** 运行环境。建议在虚拟环境中运行：

```bash
# 创建虚拟环境 (Windows PowerShell)
python -m venv .venv

# 激活虚拟环境 (Windows)
.venv\Scripts\Activate.ps1

# 激活虚拟环境 (Linux/macOS)
source .venv/bin/activate
```

### 2. 安装项目依赖
```bash
pip install -r requirements.txt
```

### 3. 配置环境变量 (可选但推荐)
复制项目根目录下的 `.env.example` 为 `.env`：
```bash
cp .env.example .env
```
用文本编辑器打开 `.env` 并填入您的大模型 API 密钥（推荐使用性价比极高的 **DeepSeek**）：
```ini
LLM_API_KEY=sk-your-deepseek-api-key
LLM_BASE_URL=https://api.deepseek.com
LLM_DEFAULT_MODEL=deepseek-chat
```
> 💡 **提示**：即使未在 `.env` 中预先配置 API Key：
> 1. 您也可以在启动后的网页右上角点击 **⚙️ 大模型配置** 在线录入并测试连通性；
> 2. 若完全不配置 API Key，系统具备完善的高保真降级机制，会自动切换到离线金融模拟器运行，绝不抛出异常阻断流程！

### 4. 启动服务
```bash
python main.py
```
终端输出如下内容即表示启动成功：
```text
INFO:     Started server process
INFO:     Waiting for application startup.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

### 5. 访问系统
在浏览器打开：
👉 **http://localhost:8000**

即可开始体验：
- 🔍 输入任意 A 股代码（如 `600519` 贵州茅台、`300750` 宁德时代、`002594` 比亚迪）
- 🎛️ 自由选择策略流派或自定义微调指标权重
- ⚡ 实时观看多智能体执行流、资金舆情感知与多空激烈辩论
- 📝 查阅高规格投研深度研报与一键模拟盘下单

---

## 🛠️ 常见问题排查 (FAQ)

1. **Q: 启动提示 `ModuleNotFoundError: No module named 'requests'`？**  
   **A:** 请确认已执行 `pip install -r requirements.txt`，最新版已包含 `requests`。

2. **Q: 网页端提示“大模型 API 连接失败”？**  
   **A:** 
   - 检查 API Key 是否有效，是否有额度；
   - 检查 Base URL 是否正确（DeepSeek 官方是 `https://api.deepseek.com`）；
   - 如果网络环境有代理，可检查终端是否正常访问该网关域名。

3. **Q: 模拟盘的数据保存在哪里？如何重置？**  
   **A:** 模拟盘数据保存在 `data/paper_portfolio.json`。如需重置为初始 100 万元全新账户，直接删除该文件或在模拟盘页面点击重置即可，系统会在下次读写时自动重新创建。

---

## 📄 授权与免责声明
本项目仅供学术研究、技术交流与个人投研学习使用。系统生成的量化指标、AI 辩论观点及投资评级均不构成任何实质性投资建议或收益承诺。证券市场有风险，入市决策需谨慎。
