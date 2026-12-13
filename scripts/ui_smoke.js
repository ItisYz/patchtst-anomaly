/* ==========================================================================
   UI 冒烟测试（Node，无浏览器）：
   用极简 DOM 桩加载 webui/app.js，对着真实运行中的 Web 服务跑一遍
   「加载 meta -> 自动打开最近一次运行 -> 渲染指标/图表/报警/报告」的流程，
   用来在没有浏览器的环境里抓 JS 报错和渲染逻辑问题。

   用法：
     python -m patchtst_anomaly web --port 8765 --no-browser &
     node scripts/ui_smoke.js http://127.0.0.1:8765
   ========================================================================== */
'use strict';

const fs = require('fs');
const path = require('path');

const BASE = (process.argv[2] || 'http://127.0.0.1:8765').replace(/\/$/, '');
const APP_JS = path.join(__dirname, '..', 'patchtst_anomaly', 'webui', 'app.js');

const problems = [];
const notes = [];

function check(condition, message) {
  if (condition) {
    notes.push(`PASS ${message}`);
  } else {
    problems.push(message);
  }
}

/* ---------------------------------------------------------------- DOM 桩 */
class ClassList {
  constructor() { this.set = new Set(); }
  add(...names) { names.forEach((n) => this.set.add(n)); }
  remove(...names) { names.forEach((n) => this.set.delete(n)); }
  toggle(name, force) {
    const on = force === undefined ? !this.set.has(name) : Boolean(force);
    if (on) this.set.add(name); else this.set.delete(name);
    return on;
  }
  contains(name) { return this.set.has(name); }
}

class Element {
  constructor(id) {
    this.id = id;
    this._html = '';
    this._text = '';
    this.value = '';
    this.disabled = false;
    this.dataset = {};
    this.style = {};
    this.classList = new ClassList();
    this.children = [];
    this.listeners = {};
    this.scrollTop = 0;
    this.scrollHeight = 1000;
    this.clientHeight = 200;
  }
  set innerHTML(value) { this._html = String(value); }
  get innerHTML() { return this._html; }
  set textContent(value) { this._text = String(value); }
  get textContent() { return this._text; }
  addEventListener(name, cb) { (this.listeners[name] = this.listeners[name] || []).push(cb); }
  querySelector() { return null; }
  querySelectorAll() { return []; }
  appendChild(child) { this.children.push(child); }
  getAttribute() { return null; }
  setAttribute() {}
}

function makeDocument() {
  const registry = new Map();
  const byId = (id) => {
    if (!registry.has(id)) registry.set(id, new Element(id));
    return registry.get(id);
  };

  const tabs = ['overview', 'anomaly_cases', 'score_distribution', 'training_curves', 'embeddings_pca', 'alerts', 'report']
    .map((name) => {
      const tab = new Element(`tab-${name}`);
      tab.dataset = { tab: name };
      tab.className = 'tab';
      return tab;
    });

  const document = {
    _registry: registry,
    _tabs: tabs,
    getElementById: (id) => byId(id),
    querySelector(selector) {
      if (selector.startsWith('#')) return byId(selector.slice(1));
      return null;
    },
    querySelectorAll(selector) {
      if (selector === '#tabs .tab') return tabs;
      return [];
    },
    addEventListener(name, cb) {
      if (name === 'DOMContentLoaded') setImmediate(cb);
    },
    body: byId('body'),
  };
  return document;
}

/* ---------------------------------------------------------------- 运行 app.js */
async function main() {
  const document = makeDocument();
  const windowStub = { addEventListener() {} };
  const intervals = [];
  const setIntervalStub = (fn, ms) => { intervals.push({ fn, ms }); return intervals.length; };
  const clearIntervalStub = () => {};
  const setTimeoutStub = (fn, ms) => 0;

  const source = fs.readFileSync(APP_JS, 'utf8');
  const runner = new Function(
    'document',
    'window',
    'fetch',
    'setInterval',
    'clearInterval',
    'setTimeout',
    'location',
    `${source}\n//# sourceURL=app.js`
  );

  process.on('unhandledRejection', (err) => problems.push(`unhandledRejection: ${err && err.stack ? err.stack : err}`));

  // 浏览器里相对路径没问题；Node 的 fetch 需要绝对 URL，这里补上
  const fetchWithBase = (url, options) =>
    fetch(String(url).startsWith('http') ? String(url) : BASE + String(url), options);

  runner(document, windowStub, fetchWithBase, setIntervalStub, clearIntervalStub, setTimeoutStub, { href: BASE });

  // 等异步初始化（meta -> view -> poll）完成
  const deadline = Date.now() + 20000;
  const metrics = () => document.getElementById('metrics').innerHTML;
  while (Date.now() < deadline && metrics().length === 0) {
    await new Promise((resolve) => setTimeout(resolve, 200));
  }

  const hasResult = metrics().length > 0;
  check(document.getElementById('env-badge').textContent.length > 0, '环境徽章有内容');
  check(document.getElementById('sel-python').innerHTML.includes('option'), '解释器下拉框已渲染');
  check(document.getElementById('presets').innerHTML.includes('preset'), '预设按钮已渲染');

  if (hasResult) {
    check(metrics().includes('点级 F1'), '指标卡渲染了点级 F1');
    check(metrics().includes('AUC-ROC'), '指标卡渲染了 AUC-ROC');
    check(document.getElementById('run-name').textContent.length > 1, '自动打开了最近一次运行');
    check(document.getElementById('downloads').innerHTML.includes('report.md'), '下载区包含报告');
    check(document.getElementById('tab-panel').innerHTML.includes('<img'), '总览 tab 渲染了图片');
    check(
      /152,?320/.test(document.getElementById('run-facts').innerHTML),
      '事实栏显示模型参数量'
    );

    // 切到“报警区间”
    const alertsTab = document._tabs.find((tab) => tab.dataset.tab === 'alerts');
    alertsTab.onclick();
    check(document.getElementById('tab-panel').innerHTML.includes('<table'), '报警 tab 渲染了表格');
    check(document.getElementById('tab-panel').innerHTML.includes('命中'), '报警表含命中列');

    // 切到“报告”
    const reportTab = document._tabs.find((tab) => tab.dataset.tab === 'report');
    reportTab.onclick();
    const reportHtml = document.getElementById('tab-panel').innerHTML;
    check(reportHtml.includes('PatchTST'), '报告 tab 渲染了 Markdown 标题');
    check(reportHtml.includes('md-table'), '报告 tab 渲染了 Markdown 表格');
    check(document.getElementById('stage-chips').innerHTML.includes('chip'), '进度阶段条已渲染');
  } else {
    // 空状态：没有历史运行，且（当前环境）没有 torch
    check(
      /未检测到|torch/i.test(document.getElementById('env-badge').textContent),
      '空状态：徽章提示 torch 缺失'
    );
    check(
      /torch|pip install/i.test(document.getElementById('empty-hint').textContent),
      '空状态：提示安装命令'
    );
    check(document.getElementById('btn-run').disabled === true, '无 torch 时开始按钮禁用');
    check(document.getElementById('empty').classList.contains('hidden') === false, '空状态卡片可见');
  }

  notes.forEach((line) => console.log(line));
  if (problems.length) {
    console.error('\nUI smoke failed:');
    problems.forEach((line) => console.error('  - ' + line));
    process.exit(1);
  }
  console.log('\nUI smoke OK');
  process.exit(0);
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
