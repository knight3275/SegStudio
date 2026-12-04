import { $ } from './utils.js';
import { state, proj } from './state.js';
import { fillTrainingModels } from './models.js';
import { parseExtra, mergeTunedExtra, setTunedValue } from './tuning.js';
import { renderRollingLog } from './ui.js';
import { createPoller } from './polling.js';

const trainPoller = createPoller({ interval: 1000, onTick: trainTick });

// ---------- 训练 ----------
// 训练参数的唯一描述表：控件 ID、类型、默认值、取值范围。
// 恢复默认、应用一键优化、启动训练都从这张表读取，新增参数只改这里。
const TRAIN_PARAMS = {
  epochs:        { id: 'tr-epochs',         kind: 'int',    default: 100, min: 1 },
  imgsz:         { id: 'tr-imgsz',          kind: 'intselect', default: '640' },
  batch:         { id: 'tr-batch',          kind: 'intselect', default: '16' },
  device:        { id: 'tr-device',         kind: 'select', default: '' },
  rect:          { id: 'tr-rect',           kind: 'bool',   default: false },
  patience:      { id: 'tr-patience',       kind: 'int',    default: 60, min: 0 },
  degrees:       { id: 'tr-degrees',        kind: 'float',  default: 0, min: -180, max: 180 },
  translate:     { id: 'tr-translate',      kind: 'float',  default: 0.1, min: 0, max: 1 },
  scale:         { id: 'tr-scale',          kind: 'float',  default: 0.5, min: 0, max: 1 },
  shear:         { id: 'tr-shear',          kind: 'float',  default: 0, min: -180, max: 180 },
  perspective:   { id: 'tr-perspective',    kind: 'float',  default: 0, min: 0, max: 0.001 },
  fliplr:        { id: 'tr-fliplr',         kind: 'float',  default: 0.5, min: 0, max: 1 },
  flipud:        { id: 'tr-flipud',         kind: 'float',  default: 0, min: 0, max: 1 },
  hsv_h:         { id: 'tr-hsvh',           kind: 'float',  default: 0.015, min: 0, max: 1 },
  hsv_s:         { id: 'tr-hsvs',           kind: 'float',  default: 0.7, min: 0, max: 1 },
  hsv_v:         { id: 'tr-hsvv',           kind: 'float',  default: 0.4, min: 0, max: 1 },
  mosaic:        { id: 'tr-mosaic',         kind: 'float',  default: 1, min: 0, max: 1 },
  mixup:         { id: 'tr-mixup',          kind: 'float',  default: 0, min: 0, max: 1 },
  cutmix:        { id: 'tr-cutmix',         kind: 'float',  default: 0, min: 0, max: 1 },
  copy_paste:    { id: 'tr-copypaste',      kind: 'float',  default: 0, min: 0, max: 1 },
  close_mosaic:  { id: 'tr-closemosaic',    kind: 'int',    default: 10, min: 0 },
  optimizer:     { id: 'tr-optimizer',      kind: 'select', default: 'auto' },
  lr0:           { id: 'tr-lr0',            kind: 'float',  default: 0.01, min: 0 },
  lrf:           { id: 'tr-lrf',            kind: 'float',  default: 0.01, min: 0, max: 1 },
  momentum:      { id: 'tr-momentum',       kind: 'float',  default: 0.937, min: 0, max: 1 },
  weight_decay:  { id: 'tr-wd',             kind: 'float',  default: 0.0005, min: 0 },
  warmup_epochs: { id: 'tr-warmup',         kind: 'float',  default: 3, min: 0 },
  warmup_momentum: { id: 'tr-warmup-momentum', kind: 'float', default: 0.8, min: 0, max: 1 },
  warmup_bias_lr: { id: 'tr-warmup-bias',   kind: 'float',  default: 0.1, min: 0 },
  cos_lr:        { id: 'tr-coslr',          kind: 'bool',   default: false },
  seed:          { id: 'tr-seed',           kind: 'int',    default: 0, min: 0 },
  deterministic: { id: 'tr-deterministic',  kind: 'bool',   default: true },
  box:           { id: 'tr-box',            kind: 'float',  default: 7.5, min: 0 },
  cls:           { id: 'tr-cls',            kind: 'float',  default: 0.5, min: 0 },
  dfl:           { id: 'tr-dfl',            kind: 'float',  default: 1.5, min: 0 },
  cls_pw:        { id: 'tr-clspw',          kind: 'float',  default: 0, min: 0, max: 1 },
  // 智能收敛：不传给 model.train，单独走 early_stop
  enabled:       { id: 'tr-es-on',          kind: 'bool',   default: false, group: 'early' },
  precision:     { id: 'tr-es-p',           kind: 'float',  default: 0.95, min: 0, max: 1, group: 'early' },
  recall:        { id: 'tr-es-r',           kind: 'float',  default: 0.95, min: 0, max: 1, group: 'early' },
  map5095:       { id: 'tr-es-map',         kind: 'float',  default: 0.9, min: 0, max: 1, group: 'early' },
  min_epochs:    { id: 'tr-es-min',         kind: 'int',    default: 20, min: 0, group: 'early' },
};

function readTrainParam(desc) {
  const el = $('#' + desc.id);
  if (!el) return desc.default;
  if (desc.kind === 'bool') return el.checked;
  if (desc.kind === 'select') return el.value;
  if (desc.kind === 'intselect') {
    const value = parseInt(el.value, 10);
    return Number.isFinite(value) ? value : parseInt(desc.default, 10);
  }
  let value = parseFloat(el.value);
  if (!Number.isFinite(value)) value = desc.default;
  if (desc.kind === 'int') value = Math.round(value);
  if (desc.min != null) value = Math.max(desc.min, value);
  if (desc.max != null) value = Math.min(desc.max, value);
  return value;
}

function collectTrainParams() {
  const train = {}, early = {};
  for (const [name, desc] of Object.entries(TRAIN_PARAMS)) {
    const value = readTrainParam(desc);
    if (desc.group === 'early') early[name] = value;
    else train[name] = value;
  }
  return { train, early };
}

$('#tr-reset').onclick = () => {
  if (!confirm('将训练参数恢复为 Ultralytics 官方默认值？\n\n' +
               '数据集 data.yaml、模型、任务名 name、输出目录 project 不会改变。')) return;
  for (const desc of Object.values(TRAIN_PARAMS)) {
    const el = $('#' + desc.id);
    if (!el) continue;
    if (desc.kind === 'bool') el.checked = desc.default;
    else el.value = String(desc.default);
  }
  $('#tr-extra').value = '';       // 清掉可能覆盖默认值的高级参数
  $('#tr-err').textContent = '';
  $('#tr-tune').style.display = 'none';
  $('#tr-tune').textContent = '';
};

// ---------- 一键优化参数（根据数据集统计） ----------
// 后端 /api/train/autotune 返回的 Ultralytics 同名参数 → 页面控件
function applyTunedParams(params) {
  for (const [name, desc] of Object.entries(TRAIN_PARAMS)) {
    if (!(name in params)) continue;
    const el = $('#' + desc.id);
    if (!el) continue;
    if (desc.kind === 'bool') el.checked = !!params[name];
    else setTunedValue(el, params[name]);
  }
}

// Any input/reset or programmatic value change while analysis is pending invalidates application.
let tuneRevision = 0;
for (const el of document.querySelectorAll('[id^="tr-"]')) {
  for (const event of ['input', 'change']) el.addEventListener(event, () => { tuneRevision++; });
}
for (const id of ['tr-reset', 'tr-start']) $('#' + id).addEventListener('click', () => { tuneRevision++; });
function tuneSnapshot() {
  return JSON.stringify(Array.from(document.querySelectorAll('input[id^="tr-"],select[id^="tr-"],textarea[id^="tr-"]'))
    .map(el => [el.id, el.value, el.checked]));
}

$('#tr-autotune').onclick = async () => {
  const dataPath = $('#tr-data').value.trim();
  if (!dataPath) {
    $('#tr-err').textContent = '请先填写「数据集 data.yaml」路径';
    $('#tr-data').focus();
    return;
  }
  let extra;
  try { extra = parseExtra($('#tr-extra').value); }
  catch (e) { $('#tr-err').textContent = e.message; return; }
  const btn = $('#tr-autotune'), label = btn.textContent;
  const revision = tuneRevision, snapshot = tuneSnapshot();
  const stale = () => revision !== tuneRevision || snapshot !== tuneSnapshot();
  btn.disabled = true; btn.textContent = '分析中…';
  $('#tr-err').textContent = '';
  $('#tr-tune').style.display = 'none';
  try {
    const p = proj($('#tr-project').value);
    const r = await fetch('/api/train/autotune', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ data: dataPath, task: (p && p.task) || 'detect',
        model: $('#tr-model-path').value.trim() || $('#tr-model').value,
        device: $('#tr-device').value, history_dir: $('#tr-outdir').value,
        resume: $('#tr-resume').checked, extra }),
    });
    const d = await r.json();
    if (stale()) {
      $('#tr-err').textContent = '分析期间训练设置已变化，已丢弃旧建议，请重新分析';
      return;
    }
    if (!r.ok) { $('#tr-err').textContent = d.error || '分析失败'; return; }
    const applicable = d.applicable === true;
    if (applicable) {
      applyTunedParams(d.params || {});
      const merged = mergeTunedExtra(extra, d.params || {}, d.extra || {});
      $('#tr-extra').value = Object.keys(merged).length ? JSON.stringify(merged) : '';
      if (d.early_stop && d.early_stop.enabled === false) $('#tr-es-on').checked = false;
    }
    const st = d.stats || {};
    const lines = [
      (applicable ? '已应用推荐参数' : '数据检查未通过，参数未修改') +
      `：训练 ${st.train_images || 0} 张 / 验证 ${st.val_images || 0} 张 / ${st.num_classes || 0} 个类别，` +
      `训练集约 ${st.instances_est || 0} 个目标（抽样 ${st.sampled_images || 0} 张）`,
      d.method || '',
      ...(d.issues || []).map(x => '需处理：' + x),
      ...(d.notes || []).map(x => '· ' + x),
    ];
    const box = $('#tr-tune');
    box.textContent = lines.join('\n');
    box.style.display = '';
  } catch (e) {
    $('#tr-err').textContent = stale() ? '训练设置已变化，请重新分析' : '分析失败: ' + e.message;
  } finally {
    btn.disabled = false; btn.textContent = label;
  }
};

// 页面初始化/直接进训练页时 onchange 不会触发，这里补一次 data.yaml 自动填充
function fillTrainDataIfEmpty() {
  const p = proj($('#tr-project').value);
  if (p && p.data_yaml && !$('#tr-data').value.trim()) {
    $('#tr-data').value = p.data_yaml;
  }
}
$('#tr-project').onchange = () => {
  const p = proj($('#tr-project').value);
  if (p && p.data_yaml) $('#tr-data').value = p.data_yaml;
  fillTrainingModels();
};
$('#tr-resume').onchange = () => {
  const on = $('#tr-resume').checked;
  $('#tr-resume-hint').style.display = on ? '' : 'none';
  if (on) {
    const sel = $('#tr-model');
    if (!/last\.pt$/i.test(sel.value)) {
      const cand = Array.from(sel.options).find(o => /last\.pt$/i.test(o.value));
      if (cand) sel.value = cand.value;
    }
  }
};
$('#tr-start').onclick = () => {
  const dataPath = $('#tr-data').value.trim();
  if (!dataPath) {
    $('#tr-err').textContent = '请先填写「数据集 data.yaml」路径';
    $('#tr-data').focus();
    return;
  }
  const { train: tuned, early } = collectTrainParams();
  const base = {
    data: dataPath, name: $('#tr-name').value, project: $('#tr-outdir').value,
  };
  let extra = {};
  try { extra = parseExtra($('#tr-extra').value); }
  catch (e) { $('#tr-err').textContent = '高级参数 JSON 解析失败: ' + e.message; return; }
  const model = $('#tr-model-path').value.trim() || $('#tr-model').value;
  const resume = $('#tr-resume').checked;
  if (resume && !/last\.pt$/i.test(model)) {
    $('#tr-err').textContent = '断点续训需要选择本地 last.pt';
    return;
  }
  const train = { ...base, ...tuned, ...extra };
  if (resume) train.resume = model;   // 传具体 checkpoint 路径，续训指定这次 run
  const cfg = { model, no_cudnn: $('#tr-nocudnn').checked, train, early_stop: early };
  $('#tr-err').textContent = '';
  fetch('/api/train/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) })
    .then(async r => {
      const d = await r.json();
      if (!r.ok) { $('#tr-err').textContent = d.error || '启动训练失败'; return; }
      $('#tr-err').textContent = '';
      $('#tr-log').textContent = '';
      pollTrain();
    })
    .catch(e => { $('#tr-err').textContent = '启动训练失败: ' + e.message; });
};
$('#tr-stop').onclick = () => fetch('/api/train/stop', { method: 'POST' });
function renderTrainStatus(s) {
  $('#tr-dot').className = 'dot' + (s.running ? ' running' : '');
  $('#tr-status').textContent = s.running ? `训练中 (pid ${s.pid})` :
    (s.returncode == null ? '空闲' : (s.returncode === 0 ? '已完成' : `已结束 (code ${s.returncode})`));
  const lines = s.logs || [];
  if (lines.length) {
    renderRollingLog($('#tr-log'), lines, s.log_start ?? 0);
  }
}

async function trainTick({ isCurrent }) {
  let s;
  try {
    s = await (await fetch('/api/train/status')).json();
  } catch (e) { return; }
  if (!isCurrent()) return;
  renderTrainStatus(s);
  if (!s.running) trainPoller.stop();
}

function pollTrain() { trainPoller.start(); }

export async function syncTrain() {
  fillTrainDataIfEmpty();
  trainPoller.start();
}
