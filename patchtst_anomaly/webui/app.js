/* ==========================================================================
   PatchTST 异常检测 Lab — 前端逻辑（无框架、无外部依赖）
   ========================================================================== */
'use strict';

const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

const CHIPS = [
  ['数据', 0.05],
  ['模型', 0.10],
  ['训练', 0.84],
  ['校准', 0.90],
  ['打分', 0.94],
  ['阈值', 0.97],
  ['报告', 1.0],
];

const PRESET_DEFAULTS = {
  quick: { epochs: 8, channels: 5 },
  standard: { epochs: 18, channels: 8 },
  deep: { epochs: 40, channels: 8 },
};

const state = {
  meta: null,
  pythons: [],
  python: null,
  preset: 'standard',
  jobId: null,
  since: 0,
  timer: null,
  result: null,
  tab: 'overview',
  running: false,
};

/* ------------------------------------------------------------------ utils */
function esc(value) {
  return String(value == null ? '' : value)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmt(value, digits = 4) {
  if (value == null || Number.isNaN(Number(value))) return '—';
  const num = Number(value);
  if (!Number.isFinite(num)) return '—';
  return num.toFixed(digits);
}

function fmtPct(value, digits = 2) {
  if (value == null || !Number.isFinite(Number(value))) return '—';
  return (Number(value) * 100).toFixed(digits) + '%';
}

function fmtInt(value) {
  if (value == null) return '—';
  return Number(value).toLocaleString('zh-CN');
}

function fmtDuration(sec) {
  if (sec == null || !Number.isFinite(Number(sec))) return '—';
  const s = Number(sec);
  if (s < 60) return `${s.toFixed(0)}s`;
  const m = Math.floor(s / 60);
  const rest = Math.round(s % 60);
  return `${m}m${String(rest).padStart(2, '0')}s`;
}

function toast(message, kind = 'ok', ms = 5200) {
  const el = $('#toast');
  el.textContent = message;
  el.className = `toast ${kind}`;
  el.classList.remove('hidden');
  clearTimeout(toast._timer);
  toast._timer = setTimeout(() => el.classList.add('hidden'), ms);
}

async function api(path, options) {
  const response = await fetch(path, options);
  let payload = null;
  try {
    payload = await response.json();
  } catch (err) {
    payload = { ok: false, error: `HTTP ${response.status}` };
  }
  if (!response.ok || payload.ok === false) {
    const error = new Error(payload.error || `HTTP ${response.status}`);
    error.payload = payload;
    error.status = response.status;
    throw error;
  }
  return payload;
}

/* ------------------------------------------------------------------- meta */
async function loadMeta() {
  try {
    const meta = await api('/api/meta');
    state.meta = meta;
    state.pythons = meta.pythons || [];
    renderPythons();
    renderPresets(meta.presets || []);
    renderRuns(meta.runs || []);
    updateEnvBadge();
    if (meta.running) {
      startPolling(meta.running);
    } else if (meta.latest) {
      await viewRun(meta.latest, true);
    }
  } catch (err) {
    toast(`初始化失败：${err.message}`, 'bad', 9000);
  }
}

function renderPythons() {
  const select = $('#sel-python');
  const list = state.pythons;
  const shortName = (fullPath) => String(fullPath).split(/[\\/]/).pop() || fullPath;
  select.innerHTML = list
    .map((item) => {
      const torch = item.torch ? `torch ${item.torch}${item.cuda ? ' · CUDA' : ''}` : '无 torch';
      const version = item.version ? `Python ${item.version}` : '';
      const label = `${shortName(item.path)}  ·  ${version}  ·  ${torch}`;
      return `<option value="${esc(item.path)}" title="${esc(item.path)}">${esc(label)}</option>`;
    })
    .join('');

  const firstOk = list.find((item) => item.ok);
  const selected = list.find((item) => item.path === state.python) || firstOk || list[0];
  if (selected) {
    state.python = selected.path;
    select.value = selected.path;
  }
  updateEnvBadge();
}

function selectedPython() {
  const path = $('#sel-python').value;
  return state.pythons.find((item) => item.path === path) || null;
}

function updateEnvBadge() {
  const badge = $('#env-badge');
  const okList = state.pythons.filter((item) => item.ok);
  if (okList.length) {
    const best = okList[0];
    badge.textContent = `${best.torch}${best.cuda ? ' · CUDA' : ' · CPU'}`;
    badge.className = 'badge badge-ok';
  } else {
    badge.textContent = '未检测到 torch';
    badge.className = 'badge badge-bad';
  }

  const current = selectedPython();
  const hint = $('#python-hint');
  const runHint = $('#run-hint');
  const emptyHint = $('#empty-hint');
  if (current && current.ok) {
    hint.textContent = `Python ${current.version} · torch ${current.torch}${current.cuda ? ' · CUDA 可用' : ' · CPU'}`;
    hint.className = 'hint';
    runHint.textContent = '训练在后台子进程运行，你可以随时关掉这个页面（任务会继续）。';
    runHint.className = 'hint';
    if (emptyHint) {
      emptyHint.textContent = '环境已就绪：左侧选预设 → 点「开始训练」，约 40 秒 ~ 2 分钟出结果。';
      emptyHint.className = 'hint center';
    }
  } else {
    hint.textContent = current ? `该解释器不可用：${current.error || '没有 torch'}` : '没有可用解释器';
    hint.className = 'hint warn';
    runHint.textContent = '先安装依赖：pip install -r requirements.txt（或 pip install torch）';
    runHint.className = 'hint warn';
    if (emptyHint) {
      emptyHint.textContent =
        '未检测到带 PyTorch 的 Python。在项目目录执行 `pip install -r requirements.txt`，然后点右上角「重新检测」即可开始。';
      emptyHint.className = 'hint warn center';
    }
  }
  syncRunButton();
}

function syncRunButton() {
  const button = $('#btn-run');
  const current = selectedPython();
  button.disabled = state.running || !current || !current.ok;
  $('#run-label').textContent = state.running ? '运行中…' : '开始训练';
  $('#run-spinner').classList.toggle('hidden', !state.running);
}

function renderPresets(presets) {
  const box = $('#presets');
  box.innerHTML = presets
    .map(
      (preset) => `
      <button type="button" class="preset ${preset.id === state.preset ? 'active' : ''}" data-preset="${esc(preset.id)}">
        <span class="p-main">
          <span class="p-label">${esc(preset.label)}</span>
          <span class="p-desc">${esc(preset.desc)}</span>
        </span>
        <span class="p-eta">${esc(preset.eta)}</span>
      </button>`
    )
    .join('');
  $$('.preset', box).forEach((button) => {
    button.addEventListener('click', () => {
      state.preset = button.dataset.preset;
      $$('.preset', box).forEach((item) => item.classList.toggle('active', item === button));
      const defaults = PRESET_DEFAULTS[state.preset];
      if (defaults) {
        $('#in-epochs').value = defaults.epochs;
        $('#in-channels').value = defaults.channels;
      }
      const preset = presets.find((item) => item.id === state.preset);
      $('#preset-eta').textContent = preset ? preset.eta : '—';
    });
  });
  const active = presets.find((item) => item.id === state.preset);
  if (active) $('#preset-eta').textContent = active.eta;
}

function renderRuns(runs) {
  const select = $('#sel-run');
  $('#runs-count').textContent = runs.length ? `${runs.length} 个` : '';
  if (!runs.length) {
    select.innerHTML = '<option value="">（还没有运行结果）</option>';
    $('#btn-view').disabled = true;
    return;
  }
  $('#btn-view').disabled = false;
  select.innerHTML = runs
    .map((run) => {
      const score = run.labeled === false ? '无标签' : `F1 ${fmt(run.f1, 3)}`;
      return `<option value="${esc(run.name)}">${esc(run.name)}  ·  ${esc(score)}  ·  ${esc(fmtDuration(run.elapsed_s))}</option>`;
    })
    .join('');
}

/* ------------------------------------------------------------------- params */
function collectParams() {
  return {
    python: $('#sel-python').value,
    preset: state.preset,
    epochs: Number($('#in-epochs').value),
    channels: Number($('#in-channels').value),
    threshold: $('#in-threshold').value,
    aggregation: $('#in-aggregation').value,
    quantile: Number($('#in-quantile').value),
    anomaly_rate: Number($('#in-rate').value),
    smooth: Number($('#in-smooth').value),
    seed: Number($('#in-seed').value),
  };
}

/* ------------------------------------------------------------------- run */
async function startRun() {
  if (state.running) return;
  const params = collectParams();
  const current = selectedPython();
  if (!current || !current.ok) {
    toast('这个 Python 没有 torch，请换一个解释器或先安装依赖。', 'bad');
    return;
  }
  state.running = true;
  syncRunButton();
  try {
    const payload = await api('/api/run', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(params),
    });
    $('#result').classList.add('hidden');
    $('#empty').classList.add('hidden');
    startPolling(payload.job_id);
  } catch (err) {
    state.running = false;
    syncRunButton();
    const text = err.payload && err.payload.error ? err.payload.error : err.message;
    const hint = err.payload && err.payload.hint ? `\n${err.payload.hint}` : '';
    toast(text + hint, 'bad', 9000);
  }
}

function startPolling(jobId) {
  state.jobId = jobId;
  state.since = 0;
  state.running = true;
  state.result = null;
  $('#progress-card').classList.remove('hidden');
  $('#empty').classList.add('hidden');
  $('#result').classList.add('hidden');
  $('#log').textContent = '';
  setProgress('准备中', 0);
  syncRunButton();
  clearInterval(state.timer);
  const tick = async () => {
    try {
      const data = await api(`/api/job/${encodeURIComponent(jobId)}?since=${state.since}`);
      if (data.lines && data.lines.length) appendLog(data.lines);
      state.since = data.next == null ? state.since : data.next;
      setProgress(data.stage, data.progress, data.status);
      if (data.status === 'done') {
        clearInterval(state.timer);
        state.running = false;
        syncRunButton();
        setProgress('完成', 1, 'done');
        renderResult(data.result);
        refreshRuns();
      } else if (data.status === 'error') {
        clearInterval(state.timer);
        state.running = false;
        syncRunButton();
        setProgress('失败', data.progress || 0, 'error');
        toast(`运行失败：${data.error || '未知错误'}`, 'bad', 12000);
      } else if (data.status === 'cancelled') {
        clearInterval(state.timer);
        state.running = false;
        syncRunButton();
        setProgress('已停止', data.progress || 0, 'error');
        toast('任务已停止。', 'bad');
      }
    } catch (err) {
      clearInterval(state.timer);
      state.running = false;
      syncRunButton();
      toast(`轮询失败：${err.message}`, 'bad', 8000);
    }
  };
  tick();
  state.timer = setInterval(tick, 900);
}

async function cancelRun() {
  if (!state.jobId) return;
  try {
    await api('/api/cancel', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ job_id: state.jobId }),
    });
    toast('已发送停止请求。', 'bad');
  } catch (err) {
    toast(`停止失败：${err.message}`, 'bad');
  }
}

async function viewRun(name, silent) {
  if (!name) return;
  try {
    const payload = await api('/api/view', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ run_name: name }),
    });
    startPolling(payload.job_id);
  } catch (err) {
    if (!silent) toast(`加载失败：${err.message}`, 'bad');
  }
}

async function refreshRuns() {
  try {
    const data = await api('/api/runs');
    renderRuns(data.runs || []);
  } catch (err) {
    /* 忽略 */
  }
}

/* ------------------------------------------------------------------- progress */
function appendLog(lines) {
  const log = $('#log');
  const nearBottom = log.scrollHeight - log.scrollTop - log.clientHeight < 60;
  log.textContent += (log.textContent ? '\n' : '') + lines.join('\n');
  if (nearBottom) log.scrollTop = log.scrollHeight;
}

function setProgress(stage, progress, status) {
  const ratio = Math.max(0, Math.min(1, Number(progress) || 0));
  $('#stage-name').textContent = stage || '准备中';
  $('#stage-pct').textContent = `${Math.round(ratio * 100)}%`;
  $('#progress-bar').style.width = `${ratio * 100}%`;

  const firstPending = CHIPS.findIndex(([, threshold]) => ratio < threshold);
  $('#stage-chips').innerHTML = CHIPS.map(([label, threshold], index) => {
    let cls = 'chip';
    if (ratio >= threshold) cls += ' done';
    else if (status !== 'done' && status !== 'error' && index === firstPending) cls += ' active';
    return `<span class="${cls}">${label}</span>`;
  }).join('');
}

/* ------------------------------------------------------------------- result */
function renderResult(result) {
  if (!result) return;
  state.result = result;
  state.tab = result.plots && result.plots.some((p) => p.name === 'overview' && p.exists) ? 'overview' : 'alerts';

  $('#progress-card').classList.add('hidden');
  $('#result').classList.remove('hidden');
  $('#empty').classList.add('hidden');

  const metrics = result.metrics || {};
  const data = result.data || {};
  const model = result.model || {};
  const training = result.training || {};

  $('#run-name').textContent = result.run_name;
  const created = result.created ? new Date(result.created * 1000).toLocaleString('zh-CN') : '';
  $('#run-meta').textContent = `${created} · 用时 ${fmtDuration(result.elapsed_s)}`;

  const files = result.files || [];
  $('#downloads').innerHTML =
    (state.since > 0 ? `<button class="btn btn-ghost btn-sm" id="btn-log">日志</button>` : '') +
    files
      .map(
        (file) =>
          `<a class="btn btn-ghost btn-sm" href="/api/job/${encodeURIComponent(state.jobId)}/file?name=${encodeURIComponent(file.name)}&download=1">${esc(file.label)}</a>`
      )
      .join('');

  const test = data.test || {};
  $('#run-facts').innerHTML = [
    ['数据 train / calib / test', `${fmtInt(data.train && data.train.length)} / ${fmtInt(data.calib && data.calib.length)} / ${fmtInt(test.length)}`],
    ['通道 · 异常段 · 异常点占比', `${fmtInt(test.channels)} · ${fmtInt(test.n_anomalies)} · ${fmtPct(test.anomaly_ratio)}`],
    ['模型参数 · patch 数 · 窗口', `${fmtInt(model.n_parameters)} · ${fmtInt(model.n_patches)} · ${fmtInt(model.context_len)}`],
    ['设备 · 训练耗时 · 最优 epoch', `${esc(training.device || '—')} · ${fmtDuration(training.train_seconds)} · ${fmtInt(training.best_epoch)}`],
  ]
    .map(([k, v]) => `<div class="fact"><span class="k">${esc(k)}</span><span class="v">${v}</span></div>`)
    .join('');

  const note = $('#run-note');
  if (result.threshold_note) {
    note.textContent = result.threshold_note;
    note.classList.remove('hidden');
  } else {
    note.textContent = '';
    note.classList.add('hidden');
  }

  renderMetrics(result);
  renderTabs();
  renderTab(state.tab);

  const logButton = $('#btn-log');
  if (logButton) {
    logButton.addEventListener('click', () => {
      $('#progress-card').classList.toggle('hidden');
      if (!$('#progress-card').classList.contains('hidden')) {
        $('#log').scrollTop = $('#log').scrollHeight;
      }
    });
  }
}

function metricCard(label, value, sub, tone) {
  return `<div class="metric ${tone || ''}">
      <div class="m-label">${esc(label)}</div>
      <div class="m-value">${value}</div>
      <div class="m-sub">${sub}</div>
    </div>`;
}

function toneFor(value, good, warn) {
  if (value == null || Number.isNaN(Number(value))) return '';
  const v = Number(value);
  if (v >= good) return 'good';
  if (v >= warn) return 'warn';
  return 'bad';
}

function renderMetrics(result) {
  const m = result.metrics || {};
  const box = $('#metrics');
  const alertCount = (result.alerts || []).length;
  const pred = m.alert_ratio != null ? m.alert_ratio : null;
  const tail = [
    metricCard('阈值', fmt(m.threshold, 3), `策略 ${esc((result.threshold && result.threshold.method) || '—')}`, ''),
    metricCard('报警区间', fmtInt(alertCount), `报警点占比 ${fmtPct(pred)}`, alertCount > 0 ? '' : 'warn'),
    metricCard('耗时', fmtDuration(result.elapsed_s), `训练 ${fmtDuration(result.training && result.training.train_seconds)}`, ''),
    metricCard(
      '模型参数',
      fmtInt(result.model && result.model.n_parameters),
      `N=${fmtInt(result.model && result.model.n_patches)} · L=${fmtInt(result.model && result.model.context_len)}`,
      ''
    ),
  ];

  if (m.labeled === false) {
    box.innerHTML =
      metricCard('测试段无标签', '—', '只输出报警统计，不计算 P/R/F1 与 AUC', 'warn') +
      metricCard('报警点占比', fmtPct(pred), `${fmtInt(m.n_alerts)} 个报警点 / ${fmtInt(m.test_points)} 点`, '') +
      tail.join('');
    return;
  }

  const point = m.point || {};
  const pa = m.point_adjusted || {};
  const range = m.range || {};
  const ref = result.reference && result.reference.metrics ? result.reference.metrics : null;
  const refF1 = ref && ref.point ? ref.point.f1 : null;

  box.innerHTML =
    metricCard('点级 F1', fmt(point.f1), `P ${fmt(point.precision)} · R ${fmt(point.recall)}`, toneFor(point.f1, 0.8, 0.5)) +
    metricCard('PA-F1', fmt(pa.f1), 'point-adjust（偏乐观）', toneFor(pa.f1, 0.8, 0.5)) +
    metricCard(
      '区间 F1',
      fmt(range.range_f1),
      `命中 ${fmtInt(range.hit_ranges)}/${fmtInt(range.n_true_ranges)} 条`,
      toneFor(range.range_f1, 0.7, 0.4)
    ) +
    metricCard('AUC-ROC', fmt(m.auc_roc), '排序质量，不依赖阈值', toneFor(m.auc_roc, 0.9, 0.75)) +
    metricCard('AUC-PR', fmt(m.auc_pr), '不平衡数据更敏感', toneFor(m.auc_pr, 0.7, 0.4)) +
    metricCard('参考上限', fmt(refF1), refF1 != null ? '测试集 best-F1，仅参考' : '未计算', '') +
    tail.join('');
}

function renderTabs() {
  $$('#tabs .tab').forEach((button) => {
    button.classList.toggle('active', button.dataset.tab === state.tab);
    button.onclick = () => {
      state.tab = button.dataset.tab;
      renderTabs();
      renderTab(state.tab);
    };
  });
}

function plotBlock(name) {
  const result = state.result;
  const info = (result.plots || []).find((item) => item.name === name);
  if (!info || !info.exists) {
    return `<div class="missing">本次运行没有生成「${esc(info ? info.title : name)}」这张图<br /><small>可能被配置关闭，或数据里没有足够异常</small></div>`;
  }
  const url = `/api/job/${encodeURIComponent(state.jobId)}/file?name=${encodeURIComponent(`plots/${name}.png`)}`;
  return `<div class="plot-wrap">
      <img src="${url}" alt="${esc(info.title)}" loading="lazy" />
      <div class="plot-cap">${esc(info.title)} — ${esc(info.desc)}</div>
    </div>`;
}

function renderTab(name) {
  const result = state.result;
  const panel = $('#tab-panel');
  if (!result) return;

  if (name === 'alerts') {
    const alerts = (result.alerts || []).slice().sort((a, b) => (b.peak_score || 0) - (a.peak_score || 0));
    if (!alerts.length) {
      panel.innerHTML = '<div class="missing">没有产生报警区间（阈值过高，或测试段确实没有异常）</div>';
      return;
    }
    const rows = alerts
      .slice(0, 200)
      .map((alert, index) => {
        const hit = alert.hit === true ? '<span class="pill ok">命中</span>' : alert.hit === false ? '<span class="pill bad">误报</span>' : '<span class="pill na">未知</span>';
        return `<tr>
            <td>${index + 1}</td>
            <td>${esc(alert.start_time)}</td>
            <td>${esc(alert.end_time)}</td>
            <td>${fmtInt(alert.length)}</td>
            <td>${fmt(alert.peak_score, 2)}</td>
            <td>${fmt(alert.mean_score, 2)}</td>
            <td>${hit}</td>
          </tr>`;
      })
      .join('');
    panel.innerHTML = `<div class="table-wrap"><table class="grid">
        <thead><tr><th>#</th><th>开始</th><th>结束</th><th>时长</th><th>峰值分</th><th>平均分</th><th>是否命中</th></tr></thead>
        <tbody>${rows}</tbody></table></div>
      <p class="plot-cap">共 ${alerts.length} 个报警区间，按峰值分数排序（最多展示 200 条）。</p>`;
    return;
  }

  if (name === 'report') {
    panel.innerHTML = `<div class="row" style="justify-content:flex-end;margin-bottom:10px">
        <a class="btn btn-ghost btn-sm" href="/api/job/${encodeURIComponent(state.jobId)}/file?name=report.md&download=1">下载 report.md</a>
      </div>
      <div class="md">${result.report_html || '<div class="missing">没有生成报告</div>'}</div>`;
    return;
  }

  if (name === 'overview') {
    const summary = result.score_summary || {};
    panel.innerHTML =
      plotBlock('overview') +
      `<p class="plot-cap">分数范围 ${fmt(summary.score_min, 2)} ~ ${fmt(summary.score_max, 2)}，
        均值 ${fmt(summary.score_mean, 2)}，P99 ${fmt(summary.score_p99, 2)}。</p>`;
    return;
  }

  panel.innerHTML = plotBlock(name);
}

/* ------------------------------------------------------------------- events */
function bindEvents() {
  $('#btn-run').addEventListener('click', startRun);
  $('#btn-cancel').addEventListener('click', cancelRun);
  $('#btn-view').addEventListener('click', () => viewRun($('#sel-run').value));
  $('#sel-python').addEventListener('change', () => {
    state.python = $('#sel-python').value;
    updateEnvBadge();
  });

  $('#btn-refresh-env').addEventListener('click', async () => {
    $('#btn-refresh-env').disabled = true;
    try {
      const data = await api('/api/interpreters?refresh=1');
      state.pythons = data.pythons || [];
      renderPythons();
      updateEnvBadge();
      toast('已重新检测解释器。');
    } catch (err) {
      toast(`检测失败：${err.message}`, 'bad');
    } finally {
      $('#btn-refresh-env').disabled = false;
    }
  });

  $('#in-quantile').addEventListener('input', () => {
    $('#v-quantile').textContent = Number($('#in-quantile').value).toFixed(3);
  });
  $('#in-rate').addEventListener('input', () => {
    $('#v-rate').textContent = (Number($('#in-rate').value) * 100).toFixed(1) + '%';
  });

  window.addEventListener('beforeunload', () => clearInterval(state.timer));
}

document.addEventListener('DOMContentLoaded', () => {
  bindEvents();
  $('#v-quantile').textContent = Number($('#in-quantile').value).toFixed(3);
  $('#v-rate').textContent = (Number($('#in-rate').value) * 100).toFixed(1) + '%';
  loadMeta();
});
