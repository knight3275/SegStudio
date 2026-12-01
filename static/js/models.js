import { $, esc } from './utils.js';
import { state, proj } from './state.js';

export async function loadModels() {
  const md = await (await fetch('/api/models')).json();
  state.models = md.models;
  fillModelList();
  fillTrainingModels();
}


// 官方预训练模型（按任务区分，首次使用 Ultralytics 会自动下载）
const BASE_MODELS = {
  segment: ['yolo26n-seg.pt', 'yolo26s-seg.pt', 'yolo26m-seg.pt', 'yolo26l-seg.pt', 'yolo26x-seg.pt'],
  detect: ['yolo26n.pt', 'yolo26s.pt', 'yolo26m.pt', 'yolo26l.pt', 'yolo26x.pt'],
  obb: ['yolo26n-obb.pt', 'yolo26s-obb.pt', 'yolo26m-obb.pt', 'yolo26l-obb.pt', 'yolo26x-obb.pt'],
};
function taskDefaultModel(task) {
  if (task === 'segment') return 'yolo26s-seg.pt';
  if (task === 'obb') return 'yolo26s-obb.pt';
  return 'yolo26s.pt';
}
export function fillTrainingModels() {
  const sel = $('#tr-model');
  if (!sel) return;
  const p = proj($('#tr-project').value);
  const task = (p && p.task) || 'segment';
  const prev = sel.value;
  const base = BASE_MODELS[task] || BASE_MODELS.detect;
  const mine = state.models.filter(m => !p || m.project === p.id || m.project == null);
  let html = '';
  if (mine.length) {
    html += '<optgroup label="本地权重">' +
      mine.map(m => `<option value="${esc(m.path)}">${esc(m.name)}（${m.task}）</option>`).join('') +
      '</optgroup>';
  }
  html += '<optgroup label="官方预训练（首次使用自动下载）">' +
    base.map(n => `<option value="${n}">${n}</option>`).join('') +
    '</optgroup>';
  sel.innerHTML = html;
  const values = Array.from(sel.options).map(o => o.value);
  const fallback = taskDefaultModel(task);
  // 本地已下载同名官方权重时优先用本地路径，避免重复下载
  const localMatch = values.find(v => v !== fallback &&
    v.replace(/\\/g, '/').split('/').pop() === fallback);
  sel.value = values.includes(prev) ? prev
    : (localMatch || (values.includes(fallback) ? fallback : (values[0] || '')));
}

function fillModelList() {
  $('#models-list').innerHTML = state.models.map(m =>
    `<option value="${m.path}">${m.name}</option>`).join('');
}
