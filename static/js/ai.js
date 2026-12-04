import { $, esc } from './utils.js';
import { state, proj } from './state.js';
import { loadModels } from './models.js';
import { refreshCurrent } from './annotate.js';
import { showModal, renderRollingLog } from './ui.js';
import { createPoller } from './polling.js';

// ---------- AI 预标注 ----------
let aiProject = null, aiOpenToken = 0, aiSummary = null, aiRunning = false;
let aiStartedHere = false;   // 本次打开 AI 面板后是否由本面板启动过任务
const aiPoller = createPoller({ interval: 700, onTick: aiTick });
function syncAiMode() {
  const examples = $('#ai-mode').value === 'examples';
  document.querySelectorAll('[data-ai-model]').forEach(el => { el.style.display = examples ? 'none' : ''; });
  $('#ai-examples-info').style.display = examples ? '' : 'none';
  $('#ai-examples-help').style.display = examples ? '' : 'none';
  $('#ai-model-help').style.display = examples ? 'none' : '';
  $('#ai-epochs-field').style.display = examples ? '' : 'none';
  if (!examples) $('#ai-options').open = true;
  $('#ai-go').textContent = examples ? '学习示例并标注剩余图片' : '开始预标注';
  $('#ai-go').disabled = aiRunning || (examples ? !aiSummary?.ready
    : !($('#ai-model-path').value.trim() || $('#ai-model').value));
  syncSamField();
}
$('#ai-mode').onchange = syncAiMode;
$('#ann-ai').onclick = openAi;
$('#ai-cancel').onclick = () => { ++aiOpenToken; aiPoller.stop(); showModal('#aimodal', false); };
$('#ai-stop').onclick = () => fetch('/api/auto_annotate/stop', { method: 'POST' });

function aiMsg(text, ok) {
  const el = $('#ai-msg');
  el.style.display = text ? '' : 'none';
  el.className = 'hint ' + (ok ? 'msg-ok' : 'err');
  el.textContent = text || '';
}

async function openAi() {
  const p = proj(state.ann.project);
  if (!p) { alert('请先选择项目'); return; }
  const token = ++aiOpenToken;
  aiProject = p.id;
  aiSummary = null;
  aiStartedHere = false;
  aiRunning = false;
  $('#ai-mode').value = 'examples';
  $('#ai-options').open = false;
  $('#ai-examples-info').textContent = '正在检查已标注示例…';
  showModal('#aimodal', true);
  syncAiMode();
  try { await loadModels(); } catch (e) { aiMsg('本地模型列表加载失败', false); }
  if (token !== aiOpenToken) return;
  $('#ai-model-path').value = '';
  $('#ai-proj').textContent = `${p.name}（${p.task}）`;
  // SAM 只用于分割项目：自动分 mask，类别需要手动指定
  $('#ai-sam-class').innerHTML = p.classes.map(c => `<option>${esc(c)}</option>`).join('');
  // 不按路径推断的任务过滤：推断可能不准，服务端加载模型后会校验真实任务
  // 但把与项目任务一致的模型排在前面，默认选中第一个匹配项
  const all = state.models.filter(m => m.project === p.id || m.project == null);
  const models = [
    ...all.filter(m => m.task === p.task),
    ...all.filter(m => m.task !== p.task),
  ];
  const sel = $('#ai-model');
  sel.innerHTML = models.length
    ? models.map(m => `<option value="${esc(m.path)}">${esc(m.name)}（${m.task}）</option>`).join('')
    : '<option value="">（没有可用模型：请先在项目设置里配置权重目录）</option>';
  // 默认选本地 s 尺寸模型（与项目任务对应），找不到再退回第一个
  const taskS = p.task === 'segment' ? 'yolo26s-seg.pt'
    : p.task === 'obb' ? 'yolo26s-obb.pt' : 'yolo26s.pt';
  const sModel = models.find(m =>
    m.path.replace(/\\/g, '/').split('/').pop().toLowerCase() === taskS.toLowerCase());
  if (models.length) sel.value = sModel ? sModel.path : models[0].path;
  syncSamField();
  syncAiMode();
  $('#ai-msg').style.display = 'none';
  $('#ai-log').textContent = '（AI 标注日志）\n';
  $('#ai-bar').style.width = '0%';
  showModal('#aimodal', true);
  pollAi();
  try {
    const response = await fetch(`/api/projects/${encodeURIComponent(p.id)}/auto_examples`);
    const summary = await response.json();
    if (token !== aiOpenToken) return;
    if (!response.ok) throw new Error(summary.error || '示例检查失败');
    aiSummary = summary;
    const counts = Object.entries(summary.class_images).map(([c, n]) => `${c}：${n} 张`).join('；');
    $('#ai-examples-info').textContent = `可用示例 ${summary.examples} 张（训练 ${summary.train} / 验证 ${summary.val}），` +
      `剩余无标注 ${summary.targets} 张。${counts}。` + [...summary.issues, ...summary.notes].join('；');
  } catch (e) {
    if (token !== aiOpenToken) return;
    $('#ai-examples-info').textContent = e.message || '示例检查失败，请重新打开';
  }
  syncAiMode();
}

const SAM_NAME_RE = /^(mobile[_-]?sam|sam\d*)([._-]|$)/i;
const FASTSAM_NAME_RE = /^fastsam/i;
function isSamPath(path) {
  const base = String(path || '').replace(/\\/g, '/').split('/').pop();
  const stem = base.replace(/\.[^.]+$/, '');
  return SAM_NAME_RE.test(stem) || FASTSAM_NAME_RE.test(stem);
}
function syncSamField() {
  const p = proj(aiProject);
  const model = $('#ai-model-path').value.trim() || $('#ai-model').value;
  const show = $('#ai-mode').value === 'model' && !!p && p.task === 'segment' && isSamPath(model);
  $('#ai-sam-field').style.display = show ? '' : 'none';
}
$('#ai-model').onchange = syncAiMode;
$('#ai-model-path').oninput = () => {
  syncAiMode();
};

$('#ai-go').onclick = async () => {
  const examples = $('#ai-mode').value === 'examples';
  const custom = $('#ai-model-path').value.trim();
  const model = custom || $('#ai-model').value;
  if (!examples && !model) { aiMsg('请选择模型或填写模型路径', false); return; }
  if (examples && !aiSummary?.ready) return;
  const body = {
    mode: examples ? 'examples' : 'model',
    model: examples ? '' : model,
    epochs: +$('#ai-epochs').value,
    scope: examples ? 'unlabeled' : $('#ai-scope').value,
    conf: +$('#ai-conf').value,
    iou: +$('#ai-iou').value,
    imgsz: +$('#ai-imgsz').value,
    device: $('#ai-device').value,
    sam_class: $('#ai-sam-class').value,
  };
  const token = aiOpenToken;
  aiPoller.stop();
  aiRunning = true;
  syncAiMode();
  let r, d;
  try {
    r = await fetch(`/api/projects/${encodeURIComponent(aiProject)}/auto_annotate`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    d = await r.json();
  } catch (e) {
    if (token !== aiOpenToken) return;
    aiRunning = false; syncAiMode(); aiMsg('请求失败，请重新打开查看任务状态', false); return;
  }
  if (token !== aiOpenToken) return;
  if (!r.ok) { aiRunning = false; syncAiMode(); aiMsg(d.error || '启动失败', false); return; }
  aiStartedHere = true;
  $('#ai-log').textContent = '';
  $('#ai-bar').style.width = '0%';
  aiMsg('', true);
  pollAi();
};

async function aiTick({ isCurrent }) {
  let s;
  try {
    s = await (await fetch('/api/auto_annotate/status')).json();
  } catch (e) { return; }
  if (!isCurrent()) return;
  const p = s.progress || {};
    aiRunning = s.running;
    syncAiMode();
    const phase = { preparing: '检查示例', learning: '学习示例', annotating: '预标注' }[s.phase] || '处理中';
    $('#ai-dot').className = 'dot' + (s.running ? ' running' : '');
    $('#ai-status').textContent = s.running ? `${phase} ${p.done || 0}/${p.total || 0}${s.pid !== aiProject ? '（其他项目）' : ''}`
      : (s.error ? '失败' : (s.stopped ? '已停止' : (s.result ? '完成' : '空闲')));
    $('#ai-bar').style.width = (p.total ? Math.round(100 * (p.done || 0) / p.total) : 0) + '%';
    $('#ai-stop').style.display = s.running ? '' : 'none';
    const logs = s.logs || [];
    if (logs.length) renderRollingLog($('#ai-log'), logs, s.log_start ?? 0);
    if (!s.running) {
      aiPoller.stop();
      if (s.error) aiMsg(s.error, false);
      else if (s.result) {
        const r = s.result;
        let msg = `完成：写入 ${r.written || 0} 张，无检测 ${r.no_detection || 0} 张` +
          `；已标记 ${r.pending_review || 0} 张待审阅`;
        if (r.unknown_classes && r.unknown_classes.length) {
          msg += `；跳过未知类别: ${r.unknown_classes.join(', ')}`;
        }
        if (r.skipped) msg += `；跳过运行期间已标注的 ${r.skipped} 张`;
        if (r.model && r.examples) msg += `；学习模型：${r.model}`;
        aiMsg(msg, true);
        if (s.pid === aiProject && aiStartedHere) { aiSummary = null; syncAiMode(); }
      }
      if (state.ann.project) refreshCurrent();
    }
}

function pollAi() { aiPoller.start(); }
