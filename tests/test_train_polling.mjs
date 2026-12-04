import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let assertions = 0;
function check(value, message) { assert.ok(value, message); assertions++; }
const flush = () => new Promise(resolve => setImmediate(resolve));

async function fixture() {
  const elements = new Map(), intervals = new Map();
  class Element {
    constructor(id) {
      this.id = id; this.value = ''; this.checked = false; this.textContent = '';
      this.style = {}; this.disabled = false; this.tagName = 'INPUT'; this.options = [];
      this.listeners = {};
    }
    addEventListener(name, cb) { (this.listeners[name] ||= []).push(cb); }
    emit(name) { for (const cb of this.listeners[name] || []) cb(); }
    add(option) { this.options.push(option); }
    focus() {}
  }
  const $ = selector => {
    const id = selector.replace(/^#/, '');
    if (!elements.has(id)) elements.set(id, new Element(id));
    return elements.get(id);
  };
  const pending = [];
  const context = vm.createContext({
    console,
    confirm: () => true,
    setInterval: fn => { const id = intervals.size + 1; intervals.set(id, fn); return id; },
    clearInterval: id => intervals.delete(id),
    document: { querySelectorAll: () => Array.from(elements.values()) },
    fetch: async () => new Promise(resolve => { pending.push(resolve); }),
  });
  const source = await fs.readFile(path.join(root, 'static/js/train.js'), 'utf8');
  const helpers = new vm.SourceTextModule(
    await fs.readFile(path.join(root, 'static/js/tuning.js'), 'utf8'), { context });
  const polling = new vm.SourceTextModule(
    await fs.readFile(path.join(root, 'static/js/polling.js'), 'utf8'), { context });
  const utils = new vm.SyntheticModule(['$'], function() { this.setExport('$', $); }, { context });
  const state = new vm.SyntheticModule(['state', 'proj'], function() {
    this.setExport('state', { tr: {} });
    this.setExport('proj', () => undefined);
  }, { context });
  const models = new vm.SyntheticModule(['fillTrainingModels'], function() {
    this.setExport('fillTrainingModels', () => {});
  }, { context });
  const ui = new vm.SyntheticModule(['renderRollingLog'], function() {
    this.setExport('renderRollingLog', () => {});
  }, { context });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(spec => ({
    './utils.js': utils, './state.js': state, './models.js': models,
    './tuning.js': helpers, './ui.js': ui, './polling.js': polling,
  })[spec]);
  await module.evaluate();
  return {
    $, intervals, pending,
    respond: (i, status) => pending[i]({ ok: true, json: async () => status }),
    syncTrain: module.namespace.syncTrain,
  };
}

{
  const f = await fixture();
  await f.syncTrain();      // 第一次：旧响应稍后返回
  await f.syncTrain();      // 第二次：新响应先返回
  check(f.pending.length === 2, 'two status requests are in flight');

  f.respond(1, { running: true, pid: 222, returncode: null, logs: [], log_start: 0 });
  await flush();
  check(f.$('#tr-status').textContent.includes('训练中 (pid 222)'), 'new response renders running state');
  check(f.intervals.size === 1, 'new poller stays active');

  // 旧请求晚到：不能覆盖状态，也不能停掉新轮询
  f.respond(0, { running: false, pid: null, returncode: null, logs: [], log_start: 0 });
  await flush();
  check(f.$('#tr-status').textContent.includes('训练中 (pid 222)'), 'stale response does not overwrite');
  check(f.intervals.size === 1, 'stale response does not stop active poller');
}

{
  const f = await fixture();
  await f.syncTrain();
  f.respond(0, { running: false, pid: null, returncode: null, logs: [], log_start: 0 });
  await flush();
  check(f.$('#tr-status').textContent.includes('空闲'), 'idle state rendered');
  check(f.intervals.size === 0, 'idle sync stops its poller');
}

console.log(`${assertions} train polling assertions passed`);
