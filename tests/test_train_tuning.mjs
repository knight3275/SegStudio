import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';

// DOM contract tests use a controlled response; no browser or training process is launched.
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let assertions = 0;
function check(value, message) { assert.ok(value, message); assertions++; }
async function fixture() {
  const elements = new Map();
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
  const source = await fs.readFile(path.join(root, 'static/js/train.js'), 'utf8');
  const html = await fs.readFile(path.join(root, 'static/index.html'), 'utf8');
  for (const match of html.matchAll(/id="(tr-[^"]+)"/g)) $('#' + match[1]);
  $('#tr-data').value = 'data.yaml'; $('#tr-model').value = 'yolo26s.pt';
  $('#tr-outdir').value = 'runs/studio'; $('#tr-autotune').textContent = '一键优化参数';
  $('#tr-imgsz').tagName = 'SELECT'; $('#tr-imgsz').options = [{ value: '640' }];
  let finish, sent;
  const context = vm.createContext({
    console, setInterval, clearInterval, confirm: () => true,
    Option: function(text, value) { this.text = text; this.value = value; },
    document: { querySelectorAll: () => Array.from(elements.values()) },
    fetch: async (_url, options) => {
      sent = JSON.parse(options.body);
      return await new Promise(resolve => { finish = resolve; });
    },
  });
  const helpers = new vm.SourceTextModule(await fs.readFile(path.join(root, 'static/js/tuning.js'), 'utf8'), { context });
  const utils = new vm.SyntheticModule(['$'], function() { this.setExport('$', $); }, { context });
  const state = new vm.SyntheticModule(['state', 'proj'], function() {
    this.setExport('state', { tr: {} }); this.setExport('proj', () => ({ task: 'detect' }));
  }, { context });
  const models = new vm.SyntheticModule(['fillTrainingModels'], function() {
    this.setExport('fillTrainingModels', () => {});
  }, { context });
  const ui = new vm.SyntheticModule(['renderRollingLog'], function() {
    this.setExport('renderRollingLog', () => {});
  }, { context });
  const polling = new vm.SyntheticModule(['createPoller'], function() {
    this.setExport('createPoller', () => ({ start() {}, stop() {} }));
  }, { context });
  const module = new vm.SourceTextModule(source, { context });
  await module.link(spec => ({ './utils.js': utils, './state.js': state, './models.js': models,
    './tuning.js': helpers, './ui.js': ui, './polling.js': polling })[spec]);
  await module.evaluate();
  return { $, helpers: helpers.namespace, request: () => sent, respond: data => finish({ ok: true, json: async () => data }) };
}
const recommendation = { applicable: true, params: { lr0: 0.0002, imgsz: 672, rect: true },
  early_stop: { enabled: false }, stats: { train_images: 32, val_images: 8, sampled_images: 32 } };
{
  const f = await fixture();
  f.$('#tr-extra').value = '{"workers":2,"amp":false,"lr0":0.01,"rect":false}';
  f.$('#tr-es-on').checked = true;
  const pending = f.$('#tr-autotune').onclick();
  check(f.request().model === 'yolo26s.pt', 'selected model sent to analysis');
  f.respond(recommendation); await pending;
  const extra = JSON.parse(f.$('#tr-extra').value);
  check(extra.workers === 2 && extra.amp === false, 'unrelated advanced parameters preserved');
  check(!('lr0' in extra) && !('rect' in extra), 'stale overrides removed');
  check(f.$('#tr-lr0').value === '0.0002', 'learning rate applied');
  check(f.$('#tr-imgsz').options.some(o => o.value === '672'), 'missing select option added');
  check(f.$('#tr-rect').checked && !f.$('#tr-es-on').checked, 'bool values applied, threshold stop disabled');
}
for (const change of ['input', 'programmatic', 'reset']) {
  const f = await fixture();
  f.$('#tr-lr0').value = '0.007';
  const pending = f.$('#tr-autotune').onclick();
  if (change === 'input') {
    f.$('#tr-data').emit('input'); // Even editing then restoring a value invalidates the response.
  } else if (change === 'programmatic') f.$('#tr-project').value = 'other';
  else f.$('#tr-reset').emit('click');
  f.respond(recommendation); await pending;
  check(f.$('#tr-lr0').value === '0.007', `${change} invalidates the old response`);
  check(f.$('#tr-err').textContent.includes('丢弃'), 'stale response explained');
}
{
  const f = await fixture();
  f.$('#tr-lr0').value = '0.007'; f.$('#tr-extra').value = '{"workers":2}';
  const pending = f.$('#tr-autotune').onclick();
  f.respond({ applicable: false, params: {}, issues: ['标签无效'], stats: {} }); await pending;
  check(f.$('#tr-lr0').value === '0.007' && f.$('#tr-extra').value === '{"workers":2}', 'quality failure preserves inputs');
  check(f.$('#tr-tune').textContent.includes('标签无效'), 'quality issue shown');
}
{
  const f = await fixture();
  for (const value of ['[]', 'null', '5']) {
    f.$('#tr-extra').value = value;
    await f.$('#tr-autotune').onclick();
    check(f.$('#tr-err').textContent.includes('JSON 对象'), 'nonobject extras rejected');
    check(!f.request(), 'no request sent for invalid extras');
  }
}
console.log(`Training tuning frontend: ${assertions} assertions passed`);
