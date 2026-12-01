import { $ } from './utils.js';
import { state, proj } from './state.js';
import { fillTrainingModels } from './models.js';

// ---------- 训练 ----------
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
  const base = {
    data: $('#tr-data').value, epochs: +$('#tr-epochs').value, imgsz: +$('#tr-imgsz').value,
    batch: +$('#tr-batch').value, device: $('#tr-device').value, name: $('#tr-name').value,
    project: $('#tr-outdir').value,
  };
  if ($('#tr-rect').checked) base.rect = true;
  const num = (id, def) => {
    const v = parseFloat($(id).value);
    return Number.isFinite(v) ? v : def;
  };
  base.patience = Math.max(0, Math.round(num('#tr-patience', 100)));
  const early = {
    enabled: $('#tr-es-on').checked,
    precision: Math.min(1, Math.max(0, num('#tr-es-p', 0.95))),
    recall: Math.min(1, Math.max(0, num('#tr-es-r', 0.95))),
    min_epochs: Math.max(0, Math.round(num('#tr-es-min', 20))),
  };
  // 训练增强参数（已与 Ultralytics 的 train 参数名对齐）
  const aug = {
    degrees: num('#tr-degrees', 0),
    translate: num('#tr-translate', 0.1),
    scale: num('#tr-scale', 0.5),
    shear: num('#tr-shear', 0),
    perspective: num('#tr-perspective', 0),
    fliplr: num('#tr-fliplr', 0.5),
    flipud: num('#tr-flipud', 0),
    hsv_h: num('#tr-hsvh', 0.015),
    hsv_s: num('#tr-hsvs', 0.7),
    hsv_v: num('#tr-hsvv', 0.4),
    mosaic: num('#tr-mosaic', 1),
    mixup: num('#tr-mixup', 0),
    cutmix: num('#tr-cutmix', 0),
    copy_paste: num('#tr-copypaste', 0),
    close_mosaic: num('#tr-closemosaic', 10),
  };
  let extra = {};
  try { if ($('#tr-extra').value.trim()) extra = JSON.parse($('#tr-extra').value); }
  catch (e) { $('#tr-err').textContent = '高级参数 JSON 解析失败: ' + e.message; return; }
  const model = $('#tr-model-path').value.trim() || $('#tr-model').value;
  const resume = $('#tr-resume').checked;
  if (resume && !/last\.pt$/i.test(model)) {
    $('#tr-err').textContent = '断点续训需要选择本地 last.pt';
    return;
  }
  const train = { ...base, ...aug, ...extra };
  if (resume) train.resume = model;   // 传具体 checkpoint 路径，续训指定这次 run
  const cfg = { model, no_cudnn: $('#tr-nocudnn').checked, train, early_stop: early };
  $('#tr-err').textContent = '';
  fetch('/api/train/start', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(cfg) })
    .then(r => r.json()).then(() => { $('#tr-log').textContent = ''; pollTrain(); });
};
$('#tr-stop').onclick = () => fetch('/api/train/stop', { method: 'POST' });
function renderTrainStatus(s) {
  $('#tr-dot').className = 'dot' + (s.running ? ' running' : '');
  $('#tr-status').textContent = s.running ? `训练中 (pid ${s.pid})` :
    (s.returncode == null ? '空闲' : (s.returncode === 0 ? '已完成' : `已结束 (code ${s.returncode})`));
  const lines = s.logs || [];
  if (lines.length) {
    // 服务端返回的是滚动窗口（最近 300 行），直接整体替换，避免条数到上限后不再刷新
    const box = $('#tr-log');
    const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
    box.textContent = lines.join('\n') + '\n';
    if (atBottom) box.scrollTop = box.scrollHeight;  // 用户手动上翻时不要强制拉到底部
  }
  if (!s.running && s.returncode != null) clearInterval(state.tr.timer);
}

function pollTrain() {
  clearInterval(state.tr.timer);
  state.tr.timer = setInterval(async () => {
    const s = await (await fetch('/api/train/status')).json();
    renderTrainStatus(s);
  }, 1000);
}

export async function syncTrain() {
  try {
    const s = await (await fetch('/api/train/status')).json();
    renderTrainStatus(s);
    if (s.running) pollTrain();
    else clearInterval(state.tr.timer);
  } catch (e) { /* 服务重启期间忽略 */ }
}
