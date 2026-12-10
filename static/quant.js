/**
 * 左侧目录页面导航 & 「量化因子实验室」前端交互模块 (static/quant.js)
 *
 * 职责：
 * 1. 管理左侧目录切换：投研协同首页 (#page-home) <-> 量化因子实验室 (#page-quant)
 * 2. 对接后端 /finance/quant/* 全套接口：因子库浏览、行情同步、单/多因子回测、相关性矩阵、截面选股、历史复盘
 * 3. 零外部依赖原生 SVG 绘图：分层组合净值曲线 + 累计/日度 RankIC 柱线图
 * 4. 跨页闭环联动：量化选股 Top-N 标的“一键送入投委会深度研判”
 */

(() => {
  const CATEGORY_LABELS = {
    all: '全部风格',
    reversal: '反转',
    momentum: '动量',
    volatility: '波动与偏度',
    liquidity: '流动性与换手',
    price_volume: '量价配合',
    intraday_pattern: '日内形态',
  };

  const quantState = {
    initialized: false,
    factors: [],
    universes: [],
    selectedCategory: 'all',
    activeFactor: 'rev_5d',
    compositeWeights: {}, // { factorName: weight }
    corrSelected: new Set(['rev_5d', 'rev_20d', 'realized_vol_20', 'turnover_vol_20', 'pv_corr_20d']),
    lastBacktest: null,
  };

  // =========================================================================
  // 一、 左侧竖向可收起导航栏控制（跨 index.html / quant.html 记忆状态）
  // =========================================================================

  const SIDEBAR_STORAGE_KEY = 'app_sidebar_collapsed';

  function applySidebarCollapsed(collapsed) {
    const sidebar = document.getElementById('appSidebar');
    const btn = document.getElementById('btnToggleSidebar');
    if (!sidebar) return;
    sidebar.classList.toggle('collapsed', Boolean(collapsed));
    if (btn) {
      btn.textContent = collapsed ? '»' : '«';
      btn.title = collapsed ? '展开左侧导航栏' : '收起左侧导航栏';
    }
  }

  function toggleAppSidebar() {
    const sidebar = document.getElementById('appSidebar');
    if (!sidebar) return;
    const next = !sidebar.classList.contains('collapsed');
    applySidebarCollapsed(next);
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, next ? '1' : '0');
    } catch (_) {
      // 忽略无痕模式或 file:// 存储限制
    }
  }

  function restoreSidebarState() {
    try {
      const saved = localStorage.getItem(SIDEBAR_STORAGE_KEY);
      if (saved === '1') applySidebarCollapsed(true);
    } catch (_) {
      // ignore
    }
  }

  function switchQuantSubTab(tabKey) {
    document.querySelectorAll('.qlab-subtab-btn').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.qtab === tabKey);
    });
    document.querySelectorAll('.qlab-subview').forEach((el) => {
      el.classList.toggle('active', el.id === `qtab-${tabKey}`);
    });
    if (tabKey === 'history') {
      loadBacktestHistory();
    }
  }

  // =========================================================================
  // 二、 初始化加载因子库与股票池
  // =========================================================================

  async function initQuantLab() {
    quantState.initialized = true;
    if (window.location.protocol === 'file:') {
      setStatus(
        '当前通过本地 file:// 直接打开页面，界面布局可正常预览；如需拉取因子库与运行回测，请启动后端 (python main.py) 并访问 http://127.0.0.1:8001/quant.html。',
        'info'
      );
      return;
    }
    await Promise.all([loadFactors(), loadUniverses(), loadBacktestHistory()]);
  }

  function setStatus(msg, level = 'info', allowQuickSynthetic = false) {
    const box = document.getElementById('qlabStatusBanner');
    if (!box) return;
    if (!msg) {
      box.className = 'qlab-status-banner';
      box.innerHTML = '';
      return;
    }
    box.className = `qlab-status-banner ${level}`;
    let html = `<span>${escapeHtml(msg)}</span>`;
    if (allowQuickSynthetic) {
      html += ` <button type="button" class="preset-btn" style="margin-left:8px;" onclick="enableSyntheticAndRun()">🧪 切换为离线合成数据立即体验</button>`;
    }
    box.innerHTML = html;
  }

  async function loadFactors() {
    try {
      const res = await fetch('/finance/quant/factors');
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = await res.json();
      quantState.factors = data.factors || [];
      if (quantState.factors.length > 0 && !quantState.factors.some((f) => f.name === quantState.activeFactor)) {
        quantState.activeFactor = quantState.factors[0].name;
      }
      renderCategoryPills();
      renderFactorList();
      renderCorrChecklist();
      renderActiveTargetSummary();
      const countEl = document.getElementById('qlabFactorCountBadge');
      if (countEl) countEl.textContent = `${quantState.factors.length} 个内置量价因子`;
    } catch (err) {
      setStatus(`加载因子库失败: ${err.message}（请确认后端服务已启动）`, 'error');
    }
  }

  async function loadUniverses() {
    try {
      const res = await fetch('/finance/quant/universes');
      if (!res.ok) return;
      quantState.universes = await res.json();
      const optionsHtml = quantState.universes
        .map((u) => `<option value="${escapeHtml(u.name)}">${escapeHtml(u.display_name)} (${u.count}股)</option>`)
        .join('');
      ['qUniverseSelect', 'qScreenUniverse', 'qCorrUniverse'].forEach((id) => {
        const sel = document.getElementById(id);
        if (sel && optionsHtml) sel.innerHTML = optionsHtml;
      });
    } catch (err) {
      console.warn('[QuantLab] 加载股票池失败:', err);
    }
  }

  // =========================================================================
  // 三、 因子库浏览与单因子 / 多因子组合选择
  // =========================================================================

  function renderCategoryPills() {
    const container = document.getElementById('qlabCategoryPills');
    if (!container) return;
    const counts = { all: quantState.factors.length };
    quantState.factors.forEach((f) => {
      counts[f.category] = (counts[f.category] || 0) + 1;
    });
    const keys = ['all', 'reversal', 'momentum', 'volatility', 'liquidity', 'price_volume', 'intraday_pattern'];
    container.innerHTML = keys
      .filter((k) => counts[k])
      .map((k) => {
        const active = quantState.selectedCategory === k ? 'active' : '';
        return `<button type="button" class="qlab-cat-pill ${active}" onclick="selectQuantCategory('${k}')">${CATEGORY_LABELS[k] || k} (${counts[k]})</button>`;
      })
      .join('');
  }

  function selectQuantCategory(cat) {
    quantState.selectedCategory = cat;
    renderCategoryPills();
    renderFactorList();
  }

  function renderFactorList() {
    const container = document.getElementById('qlabFactorList');
    if (!container) return;
    const list = quantState.factors.filter(
      (f) => quantState.selectedCategory === 'all' || f.category === quantState.selectedCategory
    );
    if (!list.length) {
      container.innerHTML = '<div style="text-align:center;color:var(--text-sub);padding:24px;">该风格暂无因子</div>';
      return;
    }

    const inComposite = Object.keys(quantState.compositeWeights);
    container.innerHTML = list
      .map((f) => {
        const isSelected = inComposite.length === 0 && quantState.activeFactor === f.name;
        const isInComp = Object.prototype.hasOwnProperty.call(quantState.compositeWeights, f.name);
        const freqs = (f.supported_frequencies || ['1d']).slice(0, 3).join('/');
        return `
          <div class="qlab-factor-item ${isSelected ? 'selected' : ''}" onclick="selectSingleFactor('${f.name}')">
            <div class="qlab-factor-row-top">
              <div class="qlab-factor-name">
                <span>${escapeHtml(f.display_name)}</span>
                <span class="qlab-factor-code">${escapeHtml(f.name)}</span>
              </div>
              <button type="button" class="act-btn ${isInComp ? 're-analyze' : ''}"
                      onclick="event.stopPropagation(); toggleCompositeFactor('${f.name}')"
                      title="加入或移出多因子合成组合">
                ${isInComp ? '✓ 已入组合' : '+ 加入组合'}
              </button>
            </div>
            <div class="qlab-factor-desc">${escapeHtml(f.description)}</div>
            <div class="qlab-factor-tags">
              <span class="qlab-mini-tag">${CATEGORY_LABELS[f.category] || f.category}</span>
              <span class="qlab-mini-tag">lookback: ${f.lookback}</span>
              <span class="qlab-mini-tag">freq: ${escapeHtml(freqs)}</span>
            </div>
          </div>`;
      })
      .join('');
  }

  function selectSingleFactor(name) {
    quantState.activeFactor = name;
    renderFactorList();
    renderActiveTargetSummary();
  }

  function toggleCompositeFactor(name) {
    if (Object.prototype.hasOwnProperty.call(quantState.compositeWeights, name)) {
      delete quantState.compositeWeights[name];
    } else {
      quantState.compositeWeights[name] = 1.0;
    }
    renderFactorList();
    renderActiveTargetSummary();
  }

  function updateCompositeWeight(name, val) {
    const num = parseFloat(val);
    quantState.compositeWeights[name] = Number.isFinite(num) ? num : 1.0;
  }

  function clearCompositeFactors() {
    quantState.compositeWeights = {};
    renderFactorList();
    renderActiveTargetSummary();
  }

  function renderActiveTargetSummary() {
    const box = document.getElementById('qlabActiveTargetBox');
    if (!box) return;
    const compKeys = Object.keys(quantState.compositeWeights);

    if (compKeys.length > 0) {
      const chips = compKeys
        .map(
          (k) => `
          <span class="qlab-chip">
            <span>${escapeHtml(k)}</span>
            <input type="number" step="0.1" value="${quantState.compositeWeights[k]}"
                   onchange="updateCompositeWeight('${k}', this.value)" title="因子合成权重">
            <button type="button" onclick="toggleCompositeFactor('${k}')" title="移除">✕</button>
          </span>`
        )
        .join('');
      box.innerHTML = `
        <div style="display:flex;justify-content:space-between;align-items:center;">
          <strong>🧬 当前回测/选股目标：多因子合成 (${compKeys.length} 个因子)</strong>
          <button type="button" class="act-btn" onclick="clearCompositeFactors()">切换回单因子</button>
        </div>
        <div class="qlab-composite-chips">${chips}</div>`;
      return;
    }

    const meta = quantState.factors.find((f) => f.name === quantState.activeFactor);
    const title = meta ? `${meta.display_name} (${meta.name})` : quantState.activeFactor;
    box.innerHTML = `
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
        <div><strong>🎯 当前回测/选股目标：单因子 ${escapeHtml(title)}</strong></div>
        <span style="font-size:11px;color:var(--text-sub);">点击左侧因子卡片【+ 加入组合】可一键切换多因子合成</span>
      </div>`;
  }

  // =========================================================================
  // 四、 数据模式与行情缓存同步
  // =========================================================================

  function onDataSourceModeChange() {
    const isSynth = document.getElementById('qUseSynthetic').checked;
    const wrap = document.getElementById('qPlantedWrap');
    if (wrap) wrap.style.display = isSynth ? 'flex' : 'none';
  }

  function enableSyntheticAndRun() {
    const cb = document.getElementById('qUseSynthetic');
    if (cb) {
      cb.checked = true;
      onDataSourceModeChange();
    }
    const planted = document.getElementById('qPlantedSignal');
    if (planted && parseFloat(planted.value) === 0) {
      planted.value = '1.2';
    }
    runQuantBacktest();
  }

  async function syncQuantMarketData() {
    const btn = document.getElementById('btnSyncQuantData');
    const universe = document.getElementById('qUniverseSelect').value || 'hs300_core';
    const start_date = document.getElementById('qStartDate').value || '2022-01-01';
    const end_date = document.getElementById('qEndDate').value || '2025-12-31';
    const frequency = document.getElementById('qFreqSelect').value || '1d';

    btn.disabled = true;
    btn.textContent = '⏳ 正在同步 A 股行情...';
    setStatus(`正在拉取股票池 ${universe} (${start_date} ~ ${end_date}, ${frequency}) 并写入本地缓存...`, 'info');

    try {
      const res = await fetch('/finance/quant/data/sync', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ universe, start_date, end_date, frequency, force_refresh: false }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      const failTip = data.failed_tickers.length ? `，失败 ${data.failed_tickers.length} 只` : '';
      setStatus(
        `✅ 同步完成：成功缓存 ${data.synced_tickers} 只标的 (${data.frequency})${failTip}。现在可以直接运行真实历史回测！`,
        data.synced_tickers > 0 ? 'success' : 'error',
        data.synced_tickers === 0
      );
    } catch (err) {
      setStatus(`同步行情失败: ${err.message}`, 'error', true);
    } finally {
      btn.disabled = false;
      btn.textContent = '🔄 同步 A 股行情缓存';
    }
  }

  // =========================================================================
  // 五、 运行因子回测与结果渲染
  // =========================================================================

  function buildTargetPayload() {
    const compKeys = Object.keys(quantState.compositeWeights);
    if (compKeys.length > 0) {
      return { composite_factors: { ...quantState.compositeWeights } };
    }
    return { factor_name: quantState.activeFactor };
  }

  async function runQuantBacktest() {
    const btn = document.getElementById('btnRunQuantBacktest');
    const useSynthetic = document.getElementById('qUseSynthetic').checked;
    const planted = parseFloat(document.getElementById('qPlantedSignal').value) || 0.0;
    const primaryHorizon = parseInt(document.getElementById('qPrimaryHorizon').value, 10) || 5;
    const horizons = Array.from(new Set([1, 5, 10, primaryHorizon])).sort((a, b) => a - b);

    const trainEnd = (document.getElementById('qTrainEnd').value || '').trim() || null;
    const validEnd = (document.getElementById('qValidEnd').value || '').trim() || null;

    const payload = {
      ...buildTargetPayload(),
      universe: document.getElementById('qUniverseSelect').value || 'hs300_core',
      start_date: document.getElementById('qStartDate').value || '2022-01-01',
      end_date: document.getElementById('qEndDate').value || '2025-12-31',
      frequency: document.getElementById('qFreqSelect').value || '1d',
      use_synthetic: useSynthetic,
      synthetic_planted_signal: useSynthetic ? planted : 0.0,
      persist: true,
      config: {
        horizons,
        primary_horizon: primaryHorizon,
        n_quantiles: parseInt(document.getElementById('qQuantiles').value, 10) || 5,
        round_trip_cost_bps: parseFloat(document.getElementById('qCostBps').value) || 20.0,
        entry_price_mode: document.getElementById('qEntryMode').value || 'next_open_to_open',
        filter_untradable: document.getElementById('qFilterUntradable').checked,
        train_end: trainEnd,
        valid_end: validEnd,
        preprocess: {
          winsorize_method: document.getElementById('qWinsorize').value || 'mad',
          standardize_method: document.getElementById('qStandardize').value || 'zscore',
          neutralize_market_cap: document.getElementById('qNeutralMcap').checked,
          neutralize_industry: document.getElementById('qNeutralInd').checked,
        },
      },
    };

    btn.disabled = true;
    btn.textContent = '⏳ 向量化回测计算中...';
    setStatus('正在计算因子矩阵、执行横截面预处理与分层组合回测...', 'info');

    try {
      const res = await fetch('/finance/quant/backtest', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);

      quantState.lastBacktest = data;
      renderBacktestResult(data);
      setStatus(
        `✅ 回测完成 (${data.run_id})：因子 ${data.factor_name} · 股票池 ${data.universe} · 频率 ${data.frequency}` +
          (useSynthetic ? '（离线合成自检数据，非真实市场表现）' : ''),
        'success'
      );
      loadBacktestHistory();
    } catch (err) {
      setStatus(`回测失败: ${err.message}`, 'error', !useSynthetic);
    } finally {
      btn.disabled = false;
      btn.textContent = '🚀 运行因子回测';
    }
  }

  function renderBacktestResult(data) {
    const sec = document.getElementById('qlabResultSection');
    if (sec) sec.style.display = 'block';

    const s = data.summary || {};
    const d = data.detail || {};

    const titleEl = document.getElementById('qlabResultMeta');
    if (titleEl) {
      titleEl.textContent = `${data.factor_name} | ${data.universe} | ${data.frequency} | ${s.n_tickers || '--'} 股 × ${s.n_bars || '--'} bar | Run ${data.run_id}`;
    }

    const ci = Array.isArray(s.ic_ci95) ? s.ic_ci95 : [null, null];
    const icSig = ci[0] != null && ci[1] != null && (ci[0] > 0 || ci[1] < 0);

    setText('qKpiIcMean', fmtNum(s.ic_mean, 4));
    setSignClass('qKpiIcMean', s.ic_mean);
    setText(
      'qKpiIcCi',
      `95%CI: [${fmtNum(ci[0], 4)}, ${fmtNum(ci[1], 4)}]${icSig ? ' · 显著' : ' · 未显著'}`
    );

    setText('qKpiIcIr', fmtNum(s.ic_ir, 2));
    setText('qKpiIcWin', `IC胜率: ${fmtPct(s.ic_win_rate)}`);

    setText('qKpiMono', fmtNum(s.monotonicity, 2));
    setSignClass('qKpiMono', s.monotonicity);
    setText('qKpiHorizon', `主持有期: ${s.primary_horizon || '--'} bar`);

    setText('qKpiLsRet', fmtPct(s.long_short_net_annual_return));
    setSignClass('qKpiLsRet', s.long_short_net_annual_return);
    setText(
      'qKpiLsSharpe',
      `夏普: ${fmtNum(s.long_short_net_sharpe, 2)} | 回撤: ${fmtPct(s.long_short_net_max_drawdown)}`
    );

    setText('qKpiLoRet', fmtPct(s.long_only_net_annual_return));
    setSignClass('qKpiLoRet', s.long_only_net_annual_return);
    setText(
      'qKpiLoSharpe',
      `多头夏普: ${fmtNum(s.long_only_net_sharpe, 2)}`
    );

    setText('qKpiTurnover', fmtPct(s.avg_top_turnover));
    setText('qKpiBotTurnover', `空头组换手: ${fmtPct(d.avg_bottom_turnover)}`);

    renderQuantileNavSvg(d.quantile_nav || {});
    renderIcSvg(d.ic_series || {});
    renderIcDecayTable(d.ic_decay || {});
    renderSplitIcTable(d.split_ic || {});
  }

  // =========================================================================
  // 六、 原生 SVG 图表渲染（零外部依赖）
  // =========================================================================

  function renderQuantileNavSvg(navObj) {
    const wrap = document.getElementById('qNavChartWrap');
    const legendWrap = document.getElementById('qNavChartLegend');
    if (!wrap) return;

    const dates = navObj.dates || [];
    const curves = navObj.curves || {};
    const qNames = Object.keys(curves);

    if (!dates.length || !qNames.length) {
      wrap.innerHTML = '<div style="text-align:center;color:var(--text-sub);padding:90px 0;">暂无足够调仓期数绘制净值曲线</div>';
      if (legendWrap) legendWrap.innerHTML = '';
      return;
    }

    const palette = ['#94a3b8', '#64748b', '#3b82f6', '#f59e0b', '#cc6b49', '#16a34a', '#0ea5e9', '#8b5cf6', '#ec4899', '#dc2626'];
    const seriesList = qNames.map((q, idx) => ({
      name: q,
      color: idx === 0 ? '#64748b' : idx === qNames.length - 1 ? '#cc6b49' : palette[idx % palette.length],
      width: idx === qNames.length - 1 || idx === 0 ? 2.2 : 1.3,
      dashed: false,
      values: curves[q] || [],
    }));

    if (Array.isArray(navObj.long_short_net) && navObj.long_short_net.length === dates.length) {
      seriesList.push({
        name: '多空净值(扣费)',
        color: '#b91c1c',
        width: 2.5,
        dashed: true,
        values: navObj.long_short_net,
      });
    }

    if (legendWrap) {
      legendWrap.innerHTML = seriesList
        .map(
          (s) => `
          <span class="qlab-legend-item">
            <span class="qlab-legend-swatch" style="background:${s.color};${s.dashed ? 'border-top:2px dashed ' + s.color + ';background:none;height:0;' : ''}"></span>
            <span>${escapeHtml(s.name)}</span>
          </span>`
        )
        .join('');
    }

    const allVals = seriesList.flatMap((s) => s.values.filter((v) => v != null && Number.isFinite(v)));
    let minV = Math.min(1.0, ...allVals);
    let maxV = Math.max(1.0, ...allVals);
    if (maxV - minV < 1e-6) {
      minV -= 0.05;
      maxV += 0.05;
    }
    const pad = (maxV - minV) * 0.08;
    minV -= pad;
    maxV += pad;

    const W = 640, H = 240, ml = 46, mr = 14, mt = 14, mb = 26;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const xAt = (i) => ml + (dates.length <= 1 ? pw / 2 : (i / (dates.length - 1)) * pw);
    const yAt = (v) => mt + ph - ((v - minV) / (maxV - minV)) * ph;

    let gridSvg = '';
    for (let g = 0; g <= 4; g++) {
      const val = minV + ((maxV - minV) * g) / 4;
      const y = yAt(val);
      gridSvg += `<line x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" stroke="#eae7df" stroke-width="1"/>`;
      gridSvg += `<text x="${ml - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#949089" font-family="monospace">${val.toFixed(2)}</text>`;
    }

    // 基准线 1.0
    const y1 = yAt(1.0);
    gridSvg += `<line x1="${ml}" y1="${y1.toFixed(1)}" x2="${W - mr}" y2="${y1.toFixed(1)}" stroke="#ded9cf" stroke-dasharray="3,3" stroke-width="1"/>`;

    const pathsSvg = seriesList
      .map((s) => {
        const pts = s.values
          .map((v, i) => (v != null && Number.isFinite(v) ? `${xAt(i).toFixed(1)},${yAt(v).toFixed(1)}` : null))
          .filter(Boolean);
        if (!pts.length) return '';
        return `<polyline fill="none" stroke="${s.color}" stroke-width="${s.width}" ${s.dashed ? 'stroke-dasharray="5,3"' : ''} points="${pts.join(' ')}"/>`;
      })
      .join('');

    const xTicks = [0, Math.floor((dates.length - 1) / 2), dates.length - 1];
    const xLabels = Array.from(new Set(xTicks))
      .map(
        (i) =>
          `<text x="${xAt(i).toFixed(1)}" y="${H - 6}" text-anchor="${i === 0 ? 'start' : i === dates.length - 1 ? 'end' : 'middle'}" font-size="10" fill="#949089" font-family="monospace">${shortDate(dates[i])}</text>`
      )
      .join('');

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${gridSvg}${pathsSvg}${xLabels}</svg>`;
  }

  function renderIcSvg(icObj) {
    const wrap = document.getElementById('qIcChartWrap');
    if (!wrap) return;

    const dates = icObj.dates || [];
    const vals = icObj.values || [];
    const cum = icObj.cumulative || [];

    if (!dates.length) {
      wrap.innerHTML = '<div style="text-align:center;color:var(--text-sub);padding:90px 0;">暂无有效 IC 序列</div>';
      return;
    }

    const validCum = cum.filter((v) => v != null && Number.isFinite(v));
    let minC = Math.min(0, ...validCum);
    let maxC = Math.max(0, ...validCum);
    if (maxC - minC < 1e-6) {
      minC -= 0.5;
      maxC += 0.5;
    }
    const padC = (maxC - minC) * 0.1;
    minC -= padC;
    maxC += padC;

    const W = 640, H = 240, ml = 46, mr = 14, mt = 14, mb = 26;
    const pw = W - ml - mr;
    const ph = H - mt - mb;
    const xAt = (i) => ml + (dates.length <= 1 ? pw / 2 : (i / (dates.length - 1)) * pw);
    const yCum = (v) => mt + ph - ((v - minC) / (maxC - minC)) * ph;

    // 日度 IC 柱子按 [-0.5, 0.5] 缩放在下半区背景层
    const yZero = yCum(0);
    const barScale = ph * 0.28;
    const step = Math.max(1, Math.floor(dates.length / 180));
    const barW = Math.max(1.2, (pw / (dates.length / step)) * 0.65);

    let gridSvg = '';
    for (let g = 0; g <= 4; g++) {
      const val = minC + ((maxC - minC) * g) / 4;
      const y = yCum(val);
      gridSvg += `<line x1="${ml}" y1="${y.toFixed(1)}" x2="${W - mr}" y2="${y.toFixed(1)}" stroke="#eae7df" stroke-width="1"/>`;
      gridSvg += `<text x="${ml - 6}" y="${(y + 3.5).toFixed(1)}" text-anchor="end" font-size="10" fill="#949089" font-family="monospace">${val.toFixed(2)}</text>`;
    }
    gridSvg += `<line x1="${ml}" y1="${yZero.toFixed(1)}" x2="${W - mr}" y2="${yZero.toFixed(1)}" stroke="#cbc6bc" stroke-dasharray="3,3" stroke-width="1"/>`;

    let barsSvg = '';
    for (let i = 0; i < dates.length; i += step) {
      const v = vals[i];
      if (v == null || !Number.isFinite(v)) continue;
      const h = Math.min(barScale, Math.abs(v) * barScale * 2.0);
      const y = v >= 0 ? yZero - h : yZero;
      const fill = v >= 0 ? 'rgba(204, 107, 73, 0.30)' : 'rgba(21, 128, 61, 0.28)';
      barsSvg += `<rect x="${(xAt(i) - barW / 2).toFixed(1)}" y="${y.toFixed(1)}" width="${barW.toFixed(1)}" height="${Math.max(1, h).toFixed(1)}" fill="${fill}"/>`;
    }

    const pts = cum
      .map((v, i) => (v != null && Number.isFinite(v) ? `${xAt(i).toFixed(1)},${yCum(v).toFixed(1)}` : null))
      .filter(Boolean);
    const lineSvg = `<polyline fill="none" stroke="#cc6b49" stroke-width="2.4" points="${pts.join(' ')}"/>`;

    const xTicks = [0, Math.floor((dates.length - 1) / 2), dates.length - 1];
    const xLabels = Array.from(new Set(xTicks))
      .map(
        (i) =>
          `<text x="${xAt(i).toFixed(1)}" y="${H - 6}" text-anchor="${i === 0 ? 'start' : i === dates.length - 1 ? 'end' : 'middle'}" font-size="10" fill="#949089" font-family="monospace">${shortDate(dates[i])}</text>`
      )
      .join('');

    wrap.innerHTML = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none">${gridSvg}${barsSvg}${lineSvg}${xLabels}</svg>`;
  }

  function renderIcDecayTable(icDecay) {
    const tbody = document.getElementById('qIcDecayBody');
    if (!tbody) return;
    const keys = Object.keys(icDecay);
    if (!keys.length) {
      tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-sub);">无数据</td></tr>';
      return;
    }
    tbody.innerHTML = keys
      .map((k) => {
        const row = icDecay[k] || {};
        const sig = row.ic_ci95_low != null && row.ic_ci95_high != null && (row.ic_ci95_low > 0 || row.ic_ci95_high < 0);
        return `
          <tr>
            <td style="font-family:var(--font-mono);font-weight:600;">${escapeHtml(k)}</td>
            <td>${row.n_periods ?? '--'}</td>
            <td class="${signCls(row.ic_mean)}" style="font-family:var(--font-mono);">${fmtNum(row.ic_mean, 4)}</td>
            <td style="font-family:var(--font-mono);">${fmtNum(row.ic_std, 4)}</td>
            <td style="font-family:var(--font-mono);font-weight:600;">${fmtNum(row.ic_ir, 2)}</td>
            <td style="font-family:var(--font-mono);">${fmtPct(row.ic_win_rate)}</td>
            <td style="font-family:var(--font-mono);">[${fmtNum(row.ic_ci95_low, 4)}, ${fmtNum(row.ic_ci95_high, 4)}] ${sig ? '✅' : ''}</td>
          </tr>`;
      })
      .join('');
  }

  function renderSplitIcTable(splitIc) {
    const card = document.getElementById('qSplitIcCard');
    const tbody = document.getElementById('qSplitIcBody');
    if (!card || !tbody) return;
    const keys = Object.keys(splitIc || {});
    if (!keys.length) {
      card.style.display = 'none';
      return;
    }
    card.style.display = 'block';
    const labels = { train: '训练集 (Train)', valid: '验证集 (Valid)', test: '测试集 (Test)', out_of_sample: '样本外 (OOS)' };
    tbody.innerHTML = keys
      .map((k) => {
        const row = splitIc[k] || {};
        return `
          <tr>
            <td><strong>${labels[k] || k}</strong></td>
            <td>${row.n_periods ?? '--'}</td>
            <td class="${signCls(row.ic_mean)}" style="font-family:var(--font-mono);">${fmtNum(row.ic_mean, 4)}</td>
            <td style="font-family:var(--font-mono);">${fmtNum(row.ic_ir, 2)}</td>
            <td style="font-family:var(--font-mono);">${fmtPct(row.ic_win_rate)}</td>
            <td style="font-family:var(--font-mono);">[${fmtNum(row.ic_ci95_low, 4)}, ${fmtNum(row.ic_ci95_high, 4)}]</td>
          </tr>`;
      })
      .join('');
  }

  // =========================================================================
  // 七、 截面选股 & 一键送入投委会深度研判
  // =========================================================================

  async function runQuantScreen() {
    const btn = document.getElementById('btnRunQuantScreen');
    const useSynthetic = document.getElementById('qUseSynthetic').checked;
    const payload = {
      ...buildTargetPayload(),
      universe: document.getElementById('qScreenUniverse').value || 'hs300_core',
      start_date: document.getElementById('qStartDate').value || '2024-01-01',
      end_date: document.getElementById('qEndDate').value || '2025-12-31',
      frequency: document.getElementById('qFreqSelect').value || '1d',
      top_n: parseInt(document.getElementById('qScreenTopN').value, 10) || 10,
      only_tradable: document.getElementById('qScreenOnlyTradable').checked,
      use_synthetic: useSynthetic,
    };

    btn.disabled = true;
    btn.textContent = '⏳ 正在计算最新截面排名...';
    try {
      const res = await fetch('/finance/quant/screen', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderScreenTable(data);
    } catch (err) {
      setStatus(`截面选股失败: ${err.message}`, 'error', !useSynthetic);
    } finally {
      btn.disabled = false;
      btn.textContent = '🔍 生成最新截面选股排名';
    }
  }

  function renderScreenTable(data) {
    const metaEl = document.getElementById('qScreenMeta');
    const tbody = document.getElementById('qScreenTableBody');
    if (metaEl) {
      metaEl.textContent = `因子: ${data.factor_name} | 股票池: ${data.universe} | 截面时点: ${shortDate(data.as_of || '--')}`;
    }
    const rows = data.candidates || [];
    if (!rows.length) {
      tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--text-sub);padding:24px;">未筛选出符合条件的标的</td></tr>';
      return;
    }

    tbody.innerHTML = rows
      .map(
        (c) => `
        <tr>
          <td style="font-family:var(--font-mono);font-weight:700;">#${c.rank}</td>
          <td style="font-family:var(--font-mono);font-weight:600;">${escapeHtml(c.ticker)}</td>
          <td><span class="badge-strategy">${escapeHtml(c.industry)}</span></td>
          <td style="font-family:var(--font-mono);font-weight:600;color:var(--accent-primary);">${fmtNum(c.score, 4)}</td>
          <td>
            <span class="qlab-pct-bar"><span class="qlab-pct-fill" style="width:${Math.min(100, Math.max(0, c.percentile))}%"></span></span>
            <span style="font-family:var(--font-mono);font-size:12px;">${fmtNum(c.percentile, 1)}%</span>
          </td>
          <td style="font-family:var(--font-mono);">¥${fmtNum(c.latest_close, 2)}</td>
          <td class="${signCls(c.ret_5bar_pct)}" style="font-family:var(--font-mono);">${c.ret_5bar_pct == null ? '--' : (c.ret_5bar_pct >= 0 ? '+' : '') + c.ret_5bar_pct.toFixed(2) + '%'}</td>
          <td>
            <button type="button" class="act-btn re-analyze" onclick="sendTickerToAgent('${escapeHtml(c.ticker)}')">
              🤖 送入投委会研判
            </button>
          </td>
        </tr>`
      )
      .join('');
  }

  function sendTickerToAgent(ticker) {
    const q = '量化因子实验室筛选进入 Top 候选，请重点复核基本面安全边际、主力资金动向与潜在风险红线';
    const params = new URLSearchParams({
      ticker,
      query: q,
      auto_analyze: '1',
    });
    window.location.href = `index.html?${params.toString()}`;
  }

  // =========================================================================
  // 八、 多因子相关性矩阵（共线性排查）
  // =========================================================================

  function renderCorrChecklist() {
    const box = document.getElementById('qCorrFactorChecks');
    if (!box) return;
    box.innerHTML = quantState.factors
      .map((f) => {
        const checked = quantState.corrSelected.has(f.name) ? 'checked' : '';
        return `
          <label>
            <input type="checkbox" value="${escapeHtml(f.name)}" ${checked}
                   onchange="toggleCorrFactor('${f.name}', this.checked)">
            <span>${escapeHtml(f.display_name)}</span>
            <span style="font-size:11px;color:var(--text-sub);font-family:var(--font-mono);">(${escapeHtml(f.name)})</span>
          </label>`;
      })
      .join('');
  }

  function toggleCorrFactor(name, checked) {
    if (checked) quantState.corrSelected.add(name);
    else quantState.corrSelected.delete(name);
  }

  async function runFactorCorrelation() {
    const names = Array.from(quantState.corrSelected);
    if (names.length < 2) {
      setStatus('请至少勾选 2 个因子再计算相关性矩阵', 'error');
      return;
    }
    const btn = document.getElementById('btnRunFactorCorr');
    const useSynthetic = document.getElementById('qUseSynthetic').checked;
    btn.disabled = true;
    btn.textContent = '⏳ 计算相关性矩阵中...';

    try {
      const res = await fetch('/finance/quant/factors/correlation', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          factor_names: names,
          universe: document.getElementById('qCorrUniverse').value || 'hs300_core',
          start_date: document.getElementById('qStartDate').value || '2022-01-01',
          end_date: document.getElementById('qEndDate').value || '2025-12-31',
          frequency: document.getElementById('qFreqSelect').value || '1d',
          method: 'spearman',
          use_synthetic: useSynthetic,
        }),
      });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
      renderCorrMatrix(data);
    } catch (err) {
      setStatus(`相关性计算失败: ${err.message}`, 'error', !useSynthetic);
    } finally {
      btn.disabled = false;
      btn.textContent = '📊 计算横截面相关性矩阵';
    }
  }

  function renderCorrMatrix(data) {
    const wrap = document.getElementById('qCorrMatrixWrap');
    if (!wrap) return;
    const names = data.factor_names || [];
    const mat = data.matrix || {};

    let html = '<table class="qlab-corr-table"><thead><tr><th>因子</th>';
    names.forEach((n) => {
      html += `<th>${escapeHtml(n)}</th>`;
    });
    html += '</tr></thead><tbody>';

    names.forEach((r) => {
      html += `<tr><th>${escapeHtml(r)}</th>`;
      names.forEach((c) => {
        const v = mat[r] ? mat[r][c] : null;
        const bg = corrColor(v);
        html += `<td style="background:${bg};font-weight:${r === c ? 700 : 500};">${v == null ? '--' : v.toFixed(2)}</td>`;
      });
      html += '</tr>';
    });
    html += '</tbody></table>';
    wrap.innerHTML = html;
  }

  function corrColor(v) {
    if (v == null || !Number.isFinite(v)) return '#fff';
    const alpha = Math.min(0.45, Math.abs(v) * 0.45);
    return v >= 0 ? `rgba(204, 107, 73, ${alpha.toFixed(2)})` : `rgba(21, 128, 61, ${alpha.toFixed(2)})`;
  }

  // =========================================================================
  // 九、 历史回测记录复盘
  // =========================================================================

  async function loadBacktestHistory() {
    const tbody = document.getElementById('qHistoryTableBody');
    if (!tbody) return;
    try {
      const res = await fetch('/finance/quant/backtests?limit=30');
      if (!res.ok) return;
      const rows = await res.json();
      if (!rows.length) {
        tbody.innerHTML = '<tr><td colspan="8" style="text-align:center;color:var(--text-sub);padding:24px;">暂无历史回测记录，请在「因子库与回测」标签页运行一次回测。</td></tr>';
        return;
      }
      tbody.innerHTML = rows
        .map((r) => {
          const s = r.summary || {};
          const dt = r.created_at ? new Date(r.created_at * 1000).toLocaleString('zh-CN', { hour12: false }) : '--';
          return `
            <tr>
              <td style="font-family:var(--font-mono);font-size:11.5px;">${escapeHtml(r.run_id)}</td>
              <td style="font-weight:600;">${escapeHtml(r.factor_name)}</td>
              <td>${escapeHtml(r.universe)} / ${escapeHtml(r.frequency)}</td>
              <td style="font-family:var(--font-mono);font-size:12px;">${shortDate(r.start_date)} ~ ${shortDate(r.end_date)}</td>
              <td class="${signCls(s.ic_mean)}" style="font-family:var(--font-mono);">${fmtNum(s.ic_mean, 4)}</td>
              <td style="font-family:var(--font-mono);">${fmtNum(s.ic_ir, 2)}</td>
              <td class="${signCls(s.long_short_net_sharpe)}" style="font-family:var(--font-mono);">${fmtNum(s.long_short_net_sharpe, 2)}</td>
              <td>
                <span style="font-size:11px;color:var(--text-sub);display:block;margin-bottom:3px;">${escapeHtml(dt)}</span>
                <button type="button" class="act-btn re-analyze" onclick="replayBacktestRun('${escapeHtml(r.run_id)}')">📈 查看详情</button>
              </td>
            </tr>`;
        })
        .join('');
    } catch (err) {
      console.warn('[QuantLab] 加载历史回测失败:', err);
    }
  }

  async function replayBacktestRun(runId) {
    try {
      const res = await fetch(`/finance/quant/backtests/${encodeURIComponent(runId)}`);
      const rec = await res.json();
      if (!res.ok) throw new Error(rec.detail || `HTTP ${res.status}`);
      switchQuantSubTab('backtest');
      renderBacktestResult(rec);
      setStatus(`📂 已复盘历史回测 ${rec.run_id} (${rec.factor_name} · ${rec.universe})`, 'info');
    } catch (err) {
      setStatus(`复盘加载失败: ${err.message}`, 'error');
    }
  }

  // =========================================================================
  // 工具函数与全局导出
  // =========================================================================

  function setText(id, val) {
    const el = document.getElementById(id);
    if (el) el.textContent = val;
  }

  function setSignClass(id, num) {
    const el = document.getElementById(id);
    if (!el) return;
    el.classList.remove('pos', 'neg');
    if (num != null && Number.isFinite(num)) {
      if (num > 0) el.classList.add('pos');
      else if (num < 0) el.classList.add('neg');
    }
  }

  function signCls(num) {
    if (num == null || !Number.isFinite(num)) return '';
    return num > 0 ? 'pnl-pos' : num < 0 ? 'pnl-neg' : '';
  }

  function fmtNum(v, digits = 2) {
    if (v == null || !Number.isFinite(v)) return '--';
    return Number(v).toFixed(digits);
  }

  function fmtPct(v) {
    if (v == null || !Number.isFinite(v)) return '--';
    return `${(Number(v) * 100).toFixed(2)}%`;
  }

  function shortDate(s) {
    if (!s) return '--';
    return String(s).slice(0, 10);
  }

  function escapeHtml(str) {
    return String(str ?? '')
      .replace(/&/g, '&amp;')
      .replace(/</g, '&lt;')
      .replace(/>/g, '&gt;')
      .replace(/"/g, '&quot;')
      .replace(/'/g, '&#39;');
  }

  // 挂载到 window 供 HTML inline 事件调用
  window.toggleAppSidebar = toggleAppSidebar;
  window.switchQuantSubTab = switchQuantSubTab;
  window.selectQuantCategory = selectQuantCategory;
  window.selectSingleFactor = selectSingleFactor;
  window.toggleCompositeFactor = toggleCompositeFactor;
  window.updateCompositeWeight = updateCompositeWeight;
  window.clearCompositeFactors = clearCompositeFactors;
  window.onDataSourceModeChange = onDataSourceModeChange;
  window.enableSyntheticAndRun = enableSyntheticAndRun;
  window.syncQuantMarketData = syncQuantMarketData;
  window.runQuantBacktest = runQuantBacktest;
  window.runQuantScreen = runQuantScreen;
  window.sendTickerToAgent = sendTickerToAgent;
  window.toggleCorrFactor = toggleCorrFactor;
  window.runFactorCorrelation = runFactorCorrelation;
  window.loadBacktestHistory = loadBacktestHistory;
  window.replayBacktestRun = replayBacktestRun;

  // 页面加载时恢复左侧导航栏折叠状态；仅在 quant.html 自动初始化量化实验室
  window.addEventListener('DOMContentLoaded', () => {
    restoreSidebarState();
    if (document.body && document.body.dataset.page === 'quant') {
      initQuantLab();
    }
  });
})();
