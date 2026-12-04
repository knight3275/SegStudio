import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';
import vm from 'node:vm';
import { fileURLToPath } from 'node:url';
const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
let assertions = 0;
function check(value, msg) { assert.ok(value, msg); assertions++; }
const flush = () => new Promise(resolve => setImmediate(resolve));
async function fixture({ready = true, deferred = false, startFail = false} = {}) {
  const elements = new Map(), calls = [], intervals = new Map();
  const $ = selector => {
    if (!elements.has(selector)) elements.set(selector, {
      value: '', textContent: '', style: {}, disabled: false,
      addEventListener() {}, dataset: {},
    });
    return elements.get(selector);
  };
  for (const [id,value] of Object.entries({'ai-epochs': '40', 'ai-conf': '0.25',
    'ai-iou': '0.45', 'ai-imgsz': '640', 'ai-scope': 'all'})) $('#' + id).value = value;
  const state = {ann: {project: 'a'}, ai: {}, models: [], projects: []};
  let respond, status = {running: false, logs: [], phase: 'idle'};
  const summary = {ready, examples: ready ? 3 : 1, targets: 7, train: 2, val: 1,
    class_images: {cloth: 3}, issues: ready ? [] : ['至少需要 3 张'], notes: []};
  const context = vm.createContext({console, alert() {}, showModal() {},
    setInterval: fn => { const id = intervals.size + 1; intervals.set(id, fn); return id; },
    clearInterval: id => intervals.delete(id),
    document: {querySelectorAll: () => []},
    fetch: async (url, options) => {
      calls.push({url, body: options?.body && JSON.parse(options.body)});
      if (url.endsWith('/auto_examples')) {
        if (deferred) return await new Promise(resolve => { respond = resolve; });
        return {ok: true, json: async () => summary};
      }
      if (url.endsWith('/auto_annotate/status')) return {ok: true, json: async () => status};
      if (url.endsWith('/auto_annotate')) {
        if (startFail) return {ok: false, json: async () => ({error: '模型不存在'})};
        status = {running: true, pid: 'a', phase: 'learning', progress: {done: 2, total: 40}, logs: []};
        return {ok: true, json: async () => ({ok: true})};
      }
      throw new Error('Unexpected URL: ' + url);
    },
  });
  function stub(exports) { return new vm.SyntheticModule(Object.keys(exports), function() {
    for (const [key,value] of Object.entries(exports)) this.setExport(key,value);
  }, {context}); }
  const polling = new vm.SourceTextModule(await fs.readFile(path.join(root,'static/js/polling.js'),'utf8'), {context});
  const modules = {
    './polling.js': polling,
    './utils.js': stub({$, qs: () => '', esc: x => x}),
    './state.js': stub({state, proj: id => ({id, name: id, task: 'detect', classes: ['cloth']})}),
    './projects.js': stub({loadProjects() {}}),
    './models.js': stub({loadModels: async () => {}}),
    './annotate.js': stub({refreshCurrent() {}, loadAnnProject() {}}),
    './ui.js': stub({showModal() {}, renderRollingLog() {}}),
  };
  const module = new vm.SourceTextModule(await fs.readFile(path.join(root,'static/js/ai.js'),'utf8'), {context});
  await module.link(spec => modules[spec]);
  await module.evaluate();
  return {$, state, calls, intervals, open: () => $('#ann-ai').onclick(),
    respond: data => respond({ok:true,json:async()=>data}), summary,
    status: value => {status = value;}, flush};
}
{
  const f = await fixture(); await f.open(); await flush();
  check(f.$('#ai-mode').value === 'examples', 'defaults to learning from examples');
  check(!f.$('#ai-go').disabled, 'examples work without selecting a model');
  check(f.$('#ai-go').textContent.includes('学习示例'), 'explicit action label');
  check(f.$('#ai-examples-info').textContent.includes('3 张'), 'shows sample count');
  f.state.ann.project = 'b';
  await f.$('#ai-go').onclick(); await flush();
  const sent = f.calls.find(c => c.body);
  check(sent.url.includes('/a/'), 'modal remains bound to its original project');
  check(sent.body.mode === 'examples' && sent.body.model === '', 'server selects the base model');
  check(sent.body.scope === 'unlabeled', 'sample mode never requests overwrite');
  check(sent.body.epochs === 40, 'sends learning budget');
  check(f.$('#ai-go').disabled, 'cannot start a second task');
  check(f.$('#ai-status').textContent.includes('学习示例 2/40'), 'shows learning phase and epochs');
  f.status({running:false,pid:'a',phase:'idle',logs:[],result:{written:1,examples:{},model:'trained.pt'}});
  await [...f.intervals.values()][0]();
  check(f.$('#ai-go').disabled, 'completed task requires a fresh sample scan');
  check(f.$('#ai-msg').textContent.includes('trained.pt'), 'shows reusable trained weights');
}
{
  const f = await fixture({ready:false}); await f.open(); await flush();
  check(f.$('#ai-go').disabled, 'insufficient examples block start');
  f.$('#ai-mode').value = 'model'; f.$('#ai-mode').onchange();
  check(f.$('#ai-go').disabled, 'existing-model mode requires weights');
  f.$('#ai-model-path').value='custom.pt'; f.$('#ai-model-path').oninput();
  check(!f.$('#ai-go').disabled, 'manual model mode remains available');
  await f.$('#ai-go').onclick(); await flush();
  const sent = f.calls.find(c => c.body);
  check(sent.body.mode === 'model' && sent.body.model === 'custom.pt', 'manual-model request unchanged');
}
{
  const f = await fixture({deferred:true}); const open = f.open(); await flush();
  f.$('#ai-cancel').onclick();
  f.respond(f.summary); await open;
  check(f.$('#ai-examples-info').textContent === '正在检查已标注示例…', 'closed modal ignores late sample response');
}
{
  const f = await fixture({startFail:true}); await f.open(); await flush();
  await f.$('#ai-go').onclick();
  check(!f.$('#ai-go').disabled, 'startup failure releases button');
  check(f.$('#ai-msg').textContent === '模型不存在', 'startup failure displayed');
}
console.log(`${assertions} example workflow assertions passed`);
