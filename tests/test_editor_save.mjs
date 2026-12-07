import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let assertions = 0;
function check(value, message) { assert.ok(value, message); assertions++; }
const flush = () => new Promise(resolve => setImmediate(resolve));
const settle = async () => { for (let i = 0; i < 4; i++) await flush(); };

async function fixture(saveResponse) {
  const elements = new Map();
  const ctx = new Proxy({}, { get: () => () => {}, set: () => true });
  const $ = selector => {
    const id = selector.replace(/^#/, '');
    if (!elements.has(id)) elements.set(id, {
      id, value: '', checked: false, textContent: '', innerHTML: '',
      style: {}, disabled: false, width: 0, height: 0, options: [],
      listeners: {},
      addEventListener(name, cb) { (this.listeners[name] ||= []).push(cb); },
      add() {},
      focus() {},
      getContext() { return ctx; },
      appendChild() {},
    });
    return elements.get(id);
  };
  const appState = {
    ann: { project: 'p', view: 'grid', navGrid: { items: ['a.png'], index: 0 } },
    ed: {
      project: 'p', rel: 'a.png', img: null, shapes: [], undo: [],
      classes: ['a'], width: 100, height: 100, scaleDown: 1, token: 0,
      session: 0, pageReq: 0, mode: 'rect', draft: [],
      selected: null, activeVertex: null, hoverVertex: null,
      hoverClose: false, mergeTarget: null,
    },
  };
  const data = {
    shapes: [{ type: 'rect', label: 'a', points: [[1, 1], [10, 10]] }],
  };
  appState.ed.shapes = data.shapes;
  appState.ed.undo = [JSON.parse(JSON.stringify(data.shapes))];
  const context = vm.createContext({
    console, alert() {}, confirm: () => true,
    setTimeout: () => 0, clearTimeout: () => {},
    localStorage: { getItem: () => null, setItem: () => {} },
    window: { addEventListener() {}, dispatchEvent() {} },
    document: { querySelectorAll: () => [] },
    Image: class { constructor() { this.src = ''; } },
    fetch: (...args) => typeof saveResponse === 'function'
      ? saveResponse(...args)
      : Promise.resolve(saveResponse),
  });
  const source = await fs.readFile(path.join(root, 'static/js/editor.js'), 'utf8');
  const utils = new vm.SyntheticModule(['$', 'qs'], function() {
    this.setExport('$', $);
    this.setExport('qs', () => '');
  }, { context });
  const state = new vm.SyntheticModule(['state', 'proj'], function() {
    this.setExport('state', appState);
    this.setExport('proj', () => ({ task: 'detect', classes: ['a'] }));
  }, { context });
  const annotate = new vm.SyntheticModule(['refreshCurrent'], function() {
    this.setExport('refreshCurrent', () => {});
  }, { context });
  const geometry = new vm.SourceTextModule(
    await fs.readFile(path.join(root, 'static/js/geometry.js'), 'utf8'), { context });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(spec => ({
    './utils.js': utils, './state.js': state, './annotate.js': annotate,
    './geometry.js': geometry,
  })[spec]);
  await module.evaluate();
  return { $, state: appState };
}

// 编辑后保存失败：必须保持脏状态，并阻止返回列表
{
  const f = await fixture({
    ok: false, status: 400,
    json: async () => ({ ok: false, error: '标签无效' }),
  });
  f.$('#editor').style.display = 'block';
  f.$('#gallery').style.display = 'none';
  f.$('#ed-undo').onclick();          // 产生一次修改，dirty=true
  await f.$('#ed-save').onclick();
  await flush();
  check(f.$('#ed-save-state').textContent.includes('保存失败'), 'save failure is shown');
  await f.$('#ed-back').onclick();
  await flush();
  check(f.$('#editor').style.display === 'block', 'failed save blocks leaving editor');
  check(f.$('#ed-save-state').textContent.includes('未离开'), 'failure keeps explanation');
}

// 保存成功：允许返回列表
{
  const f = await fixture({ ok: true, status: 200, json: async () => ({ ok: true }) });
  f.$('#editor').style.display = 'block';
  f.$('#gallery').style.display = 'none';
  f.$('#ed-undo').onclick();
  await f.$('#ed-save').onclick();
  await flush();
  await f.$('#ed-back').onclick();
  await flush();
  check(f.$('#editor').style.display === 'none', 'successful save allows leaving');
  check(f.$('#gallery').style.display === 'block', 'gallery shown after leaving');
  check(f.$('#ed-info').textContent.includes('a.png'), 'info keeps filename after save');
  check(f.$('#ed-info').textContent.includes('个标注'), 'info keeps count after save');
  check(f.$('#ed-save-state').textContent.includes('已保存'), 'save state shown separately');
}

// 自动保存开启时失败：同样必须阻止离开
{
  const f = await fixture({
    ok: false, status: 400,
    json: async () => ({ ok: false, error: '标签无效' }),
  });
  f.$('#editor').style.display = 'block';
  f.$('#gallery').style.display = 'none';
  f.$('#ed-autosave').checked = true;
  f.$('#ed-undo').onclick();          // 触发自动保存并失败
  await settle();
  await f.$('#ed-back').onclick();    // 离开前会再次尝试自动保存
  await settle();
  check(f.$('#editor').style.display === 'block', 'autosave failure blocks leaving');
  check(f.$('#ed-save-state').textContent.includes('未离开'), 'autosave failure keeps explanation');
}

// 保存进行中继续编辑：第一次成功不能把后续修改标记为已保存
{
  const calls = [];
  const f = await fixture(() => new Promise(resolve => calls.push(resolve)));
  f.$('#editor').style.display = 'block';
  f.$('#gallery').style.display = 'none';
  f.$('#ed-autosave').checked = true;
  f.state.ed.undo.push(JSON.parse(JSON.stringify(f.state.ed.shapes)));
  f.$('#ed-undo').onclick();          // 修改 1，开始保存 1
  await settle();
  check(calls.length === 1, 'first autosave starts');
  f.$('#ed-undo').onclick();          // 保存 1 在途时修改 2
  await settle();
  check(calls.length === 1, 'second save waits for the first');
  calls[0]({ ok: true, status: 200, json: async () => ({ ok: true }) });
  await settle();
  check(calls.length === 2, 'edit during save queues another save');
  calls[1]({ ok: true, status: 200, json: async () => ({ ok: true }) });
  await settle();
  await f.$('#ed-back').onclick();
  await settle();
  check(f.$('#editor').style.display === 'none', 'leaving allowed after queued save succeeds');
}

// 手动保存失败后重试成功，再返回列表
{
  const fail = { ok: false, status: 400, json: async () => ({ ok: false, error: '写入失败' }) };
  const success = { ok: true, status: 200, json: async () => ({ ok: true }) };
  const responses = [fail, success];
  const f = await fixture(async () => responses.shift());
  f.$('#editor').style.display = 'block';
  f.$('#gallery').style.display = 'none';
  f.$('#ed-undo').onclick();
  await f.$('#ed-save').onclick();    // 第一次失败
  await settle();
  await f.$('#ed-back').onclick();
  await settle();
  check(f.$('#editor').style.display === 'block', 'manual failure blocks leaving before retry');
  await f.$('#ed-save').onclick();    // 重试成功
  await settle();
  await f.$('#ed-back').onclick();
  await settle();
  check(f.$('#editor').style.display === 'none', 'retry success allows leaving');
}

console.log(`${assertions} editor save assertions passed`);
