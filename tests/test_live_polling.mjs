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
  const fetchCalls = [];
  let createdUrls = 0;
  const $ = selector => {
    const id = selector.replace(/^#/, '');
    if (!elements.has(id)) elements.set(id, {
      id, value: '', checked: false, textContent: '', innerHTML: '',
      style: {}, disabled: false, appendChild() {},
    });
    return elements.get(id);
  };
  class Image {
    constructor() { this.src = ''; this.onerror = null; }
  }
  const context = vm.createContext({
    console, alert() {}, Image,
    URL: {
      createObjectURL() { createdUrls++; return 'blob:x'; },
      revokeObjectURL() {},
    },
    setInterval: fn => { const id = intervals.size + 1; intervals.set(id, fn); return id; },
    clearInterval: id => intervals.delete(id),
    fetch: async url => new Promise(resolve => fetchCalls.push({ url, resolve })),
  });
  const source = await fs.readFile(path.join(root, 'static/js/live.js'), 'utf8');
  const polling = new vm.SourceTextModule(
    await fs.readFile(path.join(root, 'static/js/polling.js'), 'utf8'), { context });
  const utils = new vm.SyntheticModule(['$', 'qs'], function() {
    this.setExport('$', $);
    this.setExport('qs', () => '');
  }, { context });
  const appState = { lv: { streaming: false } };
  const state = new vm.SyntheticModule(['state'], function() {
    this.setExport('state', appState);
  }, { context });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(spec => ({
    './utils.js': utils, './state.js': state, './polling.js': polling,
  })[spec]);
  await module.evaluate();
  return {
    $, state: appState, intervals, fetchCalls,
    createdUrls: () => createdUrls,
    start: () => $('#lv-start').onclick(),
    stop: () => $('#lv-stop').onclick(),
  };
}

{
  const f = await fixture();
  f.$('#lv-model').value = 'm.pt';
  f.$('#lv-source').value = 'file';
  f.$('#lv-file').value = 'x.png';
  f.$('#lv-loop').checked = false;

  const startPromise = f.start();
  await flush();
  check(f.fetchCalls[0].url.includes('/api/live/stop'), 'start stops the previous worker');
  f.fetchCalls[0].resolve({ ok: true, json: async () => ({ ok: true, stopped: true }) });
  await flush();
  check(f.fetchCalls[1].url.includes('/api/live/image'), 'start requests image inference');

  const stopPromise = f.stop();
  await flush();
  f.fetchCalls[2].resolve({ ok: true, json: async () => ({ ok: true, stopped: true }) });
  await stopPromise;
  await flush();
  check(f.$('#lv-box').innerHTML.includes('已停止'), 'stop message rendered');
  check(f.state.lv.streaming === false, 'streaming flag cleared');

  // 停止后图片响应才返回：不能重新显示结果
  f.fetchCalls[1].resolve({ ok: true, headers: { get: () => null }, blob: async () => ({}) });
  await startPromise;
  await flush();
  check(f.createdUrls() === 0, 'stale image response does not create preview');
  check(f.$('#lv-box').innerHTML.includes('已停止'), 'stale image response does not overwrite stop UI');
  check(f.$('#lv-err').textContent === '已停止', 'stale image response does not overwrite status');
  check(f.intervals.size === 0, 'no poller left running');
}

// 启动瞬间状态可能先返回 running:false；不能因此永久停止轮询
{
  const f = await fixture();
  f.$('#lv-model').value = 'm.pt';
  f.$('#lv-source').value = 'camera';
  await f.start();
  await flush();
  check(f.fetchCalls.length === 1, 'stream start polls immediately');
  f.fetchCalls[0].resolve({ json: async () => ({ running: false, stats: {} }) });
  await flush();
  check(f.intervals.size === 1, 'startup running:false keeps polling');
  check(f.state.lv.streaming === true, 'streaming stays true during startup');

  f.intervals.values().next().value();   // 手动触发下一次轮询
  await flush();
  f.fetchCalls[1].resolve({ json: async () => ({ running: true, stats: { fps: 12 } }) });
  await flush();
  check(f.intervals.size === 1, 'running poller stays active');

  f.intervals.values().next().value();
  await flush();
  f.fetchCalls[2].resolve({ json: async () => ({ running: false, stats: {} }) });
  await flush();
  check(f.intervals.size === 0, 'poller stops after a run that had started');
}

console.log(`${assertions} live polling assertions passed`);
