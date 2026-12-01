import { $, qs, esc } from './utils.js';
import { state, proj } from './state.js';
import { loadProjects } from './projects.js';
import { loadModels } from './models.js';
import { refreshCurrent, loadAnnProject } from './annotate.js';

// ---------- AI 预标注 ----------
$('#ann-ai').onclick = openAi;
$('#ai-cancel').onclick = () => { clearInterval(state.ai.timer); showModal('#aimodal', false); };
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
  await loadModels();                 // 打开弹窗前重新扫描权重目录，避免用到启动时的旧列表
  $('#ai-model-path').value = '';
  $('#ai-proj').textContent = `${p.name}（${p.task}）`;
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
  $('#ai-go').disabled = !models.length;
  $('#ai-msg').style.display = 'none';
  $('#ai-log').textContent = '（AI 标注日志）\n';
  state.ai.shown = 0;
  $('#ai-bar').style.width = '0%';
  showModal('#aimodal', true);
  pollAi();
}

$('#ai-model-path').oninput = () => {
  $('#ai-go').disabled = !($('#ai-model-path').value.trim() || $('#ai-model').value);
};

$('#ai-go').onclick = async () => {
  const custom = $('#ai-model-path').value.trim();
  const model = custom || $('#ai-model').value;
  if (!model) { aiMsg('请选择模型或填写模型路径', false); return; }
  const body = {
    model,
    scope: $('#ai-scope').value,
    conf: +$('#ai-conf').value,
    iou: +$('#ai-iou').value,
    imgsz: +$('#ai-imgsz').value,
    device: $('#ai-device').value,
  };
  const r = await fetch(`/api/projects/${encodeURIComponent(state.ann.project)}/auto_annotate`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { aiMsg(d.error || '启动失败', false); return; }
  $('#ai-log').textContent = '';
  state.ai.shown = 0;
  $('#ai-bar').style.width = '0%';
  aiMsg('', true);
  pollAi();
};

function pollAi() {
  clearInterval(state.ai.timer);
  const tick = async () => {
    let s;
    try {
      s = await (await fetch('/api/auto_annotate/status')).json();
    } catch (e) { return; }
    const p = s.progress || {};
    const hasModel = !!$('#ai-model').value || !!$('#ai-model-path').value.trim();
    $('#ai-dot').className = 'dot' + (s.running ? ' running' : '');
    $('#ai-status').textContent = s.running ? `标注中 ${p.done || 0}/${p.total || 0}`
      : (s.error ? '失败' : (s.stopped ? '已停止' : (s.result ? '完成' : '空闲')));
    $('#ai-bar').style.width = (p.total ? Math.round(100 * (p.done || 0) / p.total) : 0) + '%';
    $('#ai-stop').style.display = s.running ? '' : 'none';
    $('#ai-go').disabled = s.running || !hasModel;
    const logs = s.logs || [];
    if (logs.length > state.ai.shown) {
      const box = $('#ai-log');
      if (state.ai.shown === 0) box.textContent = '';
      box.textContent += logs.slice(state.ai.shown).join('\n') + '\n';
      state.ai.shown = logs.length;
      box.scrollTop = box.scrollHeight;
    }
    if (!s.running) {
      clearInterval(state.ai.timer);
      if (s.error) aiMsg(s.error, false);
      else if (s.result) {
        const r = s.result;
        let msg = `完成：写入 ${r.written || 0} 张，无检测 ${r.no_detection || 0} 张` +
          `；已标记 ${r.pending_review || 0} 张待审阅`;
        if (r.unknown_classes && r.unknown_classes.length) {
          msg += `；跳过未知类别: ${r.unknown_classes.join(', ')}`;
        }
        aiMsg(msg, true);
      }
      if (state.ann.project) refreshCurrent();
    }
  };
  state.ai.timer = setInterval(tick, 700);
  tick();
}
function askUnlabeled(scan, onChoice) {
  const n = scan.unlabeled || 0;
  $('#um-text').textContent = `发现 ${n} 张图片没有标注文件（共 ${scan.total || 0} 张）。` +
    '这些可能是漏标注，也可能是刻意的背景样本。请选择处理方式：';
  const samples = (scan.unlabeled_samples || []).slice(0, 5);
  $('#um-samples').textContent = samples.length
    ? '示例：' + samples.join('、') + (n > samples.length ? ' …' : '')
    : '';
  showModal('#umodal', true);
  const done = (c) => { showModal('#umodal', false); onChoice(c); };
  $('#um-include').onclick = () => done('include');
  $('#um-skip').onclick = () => done('skip');
  $('#um-cancel').onclick = () => done('cancel');
}

// ---------- 数据整理 ----------
async function postConvert(body, includeUnlabeled) {
  body.include_unlabeled = includeUnlabeled;
  const r = await fetch('/api/dataset/convert', {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { $('#cv-err').textContent = d.error || '启动失败'; return false; }
  state.cv.shown = 0;
  $('#cv-log').textContent = '';
  $('#cv-bar').style.width = '0%';
  pollConvert();
  return true;
}

$('#cv-start').onclick = async () => {
  const body = {
    source: $('#cv-source').value,
    target: $('#cv-target').value,
    task: $('#cv-task').value,
    input_dir: $('#cv-input').value.trim(),
    output_dir: $('#cv-output').value.trim(),
    classes: $('#cv-classes').value,
    val_ratio: +$('#cv-val').value,
    seed: +$('#cv-seed').value,
  };
  $('#cv-err').textContent = '';
  if (!body.input_dir || !body.output_dir) {
    $('#cv-err').textContent = '请填写输入目录和输出目录';
    return;
  }
  $('#cv-start').disabled = true;
  $('#cv-status').textContent = '扫描标注…';
  try {
    const r = await fetch('/api/dataset/scan', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: body.source, task: body.task,
                             input_dir: body.input_dir, classes: body.classes }) });
    const s = await r.json();
    if (!r.ok) { $('#cv-err').textContent = s.error || '扫描失败'; return; }
    if (s.unlabeled > 0) {
      askUnlabeled(s, async (choice) => {
        if (choice === 'cancel') { $('#cv-status').textContent = '空闲'; return; }
        await postConvert(body, choice === 'include');
      });
    } else {
      await postConvert(body, true);
    }
  } finally {
    $('#cv-start').disabled = false;
  }
};
$('#cv-stop').onclick = () => fetch('/api/dataset/stop', { method: 'POST' });

function pollConvert() {
  clearInterval(state.cv.timer);
  state.cv.timer = setInterval(async () => {
    const s = await (await fetch('/api/dataset/status')).json();
    const p = s.progress || {};
    $('#cv-dot').className = 'dot' + (s.running ? ' running' : '');
    $('#cv-status').textContent = s.running
      ? `整理中 ${p.done || 0}/${p.total || 0}`
      : (s.error ? '失败' : (s.stopped ? '已停止' : (s.result ? '完成' : '空闲')));
    $('#cv-bar').style.width = (p.total ? Math.round(100 * (p.done || 0) / p.total) : 0) + '%';
    const logs = s.logs || [];
    if (logs.length > state.cv.shown) {
      const box = $('#cv-log');
      box.textContent += logs.slice(state.cv.shown).join('\n') + '\n';
      state.cv.shown = logs.length;
      box.scrollTop = box.scrollHeight;
    }
    if (!s.running) {
      clearInterval(state.cv.timer);
      if (s.error) $('#cv-err').textContent = s.error;
      if (s.result) showConvertResult(s.result);
    }
  }, 600);
}

function showConvertResult(r) {
  const lines = [];
  lines.push(`== 结果 ==`);
  lines.push(`源格式: ${r.source} · 类别: ${(r.classes || []).join(', ')}`);
  lines.push(`train ${r.train} 张 · val ${r.val} 张`);
  if (r.skipped_unlabeled) lines.push(`已跳过 ${r.skipped_unlabeled} 张无标注图片`);
  if (r.outputs && r.outputs.yolo) lines.push(`YOLO 数据集: ${r.outputs.yolo}`);
  if (r.data_yaml) lines.push(`data.yaml: ${r.data_yaml}`);
  if (r.outputs && r.outputs.labelme) lines.push(`LabelMe 数据集: ${r.outputs.labelme}`);
  if (r.warnings && r.warnings.length) lines.push(`警告 ${r.warnings.length} 条，详见上方日志`);
  const box = $('#cv-log');
  box.textContent += '\n' + lines.join('\n') + '\n';
  box.scrollTop = box.scrollHeight;
}

// ---------- 导出 YOLO 训练集 ----------
$('#ann-export').onclick = () => {
  const p = proj(state.ann.project);
  if (!p) { alert('请先选择项目'); return; }
  $('#em-proj').textContent = `${p.name}（${p.classes.join(', ')}）`;
  $('#em-task').value = p.task;
  $('#em-out').value = '';
  $('#em-msg').style.display = 'none';
  showModal('#emodal', true);
  $('#em-out').focus();
};
$('#em-cancel').onclick = () => showModal('#emodal', false);
function emMsg(text, ok) {
  const el = $('#em-msg');
  el.style.display = '';
  el.className = 'hint ' + (ok ? 'msg-ok' : 'err');
  el.textContent = text;
}
async function postExport(pid, body, includeUnlabeled) {
  body.include_unlabeled = includeUnlabeled;
  const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/export_dataset`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const d = await r.json();
  if (!r.ok) { emMsg(d.error || '导出失败', false); return false; }
  showModal('#emodal', false);
  // 复用「数据整理」页显示进度与结果
  document.querySelector('nav button[data-tab="convert"]').click();
  state.cv.shown = 0;
  $('#cv-log').textContent = '';
  $('#cv-bar').style.width = '0%';
  $('#cv-err').textContent = '';
  pollConvert();
  return true;
}

$('#em-go').onclick = async () => {
  const pid = state.ann.project;
  const body = {
    output_dir: $('#em-out').value.trim(),
    task: $('#em-task').value,
    val_ratio: +$('#em-val').value,
    seed: +$('#em-seed').value,
  };
  if (!body.output_dir) { emMsg('请填写输出目录', false); return; }
  $('#em-go').disabled = true;
  try {
    // 先扫描项目，确认无标注图片怎么处理
    const cr = await fetch(`/api/projects/${encodeURIComponent(pid)}/config`);
    const cfg = await cr.json();
    if (!cr.ok) { emMsg(cfg.error || '读取项目配置失败', false); return; }
    const input = cfg.resolved && cfg.resolved.image_dir;
    if (!input) { emMsg('项目的图片目录不存在', false); return; }
    const sr = await fetch('/api/dataset/scan', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ source: cfg.format, task: body.task,
                             input_dir: input,
                             label_dir: (cfg.resolved && cfg.resolved.label_dir) || '',
                             classes: cfg.classes }) });
    const s = await sr.json();
    if (!sr.ok) { emMsg(s.error || '扫描失败', false); return; }
    if (s.unlabeled > 0) {
      askUnlabeled(s, (choice) => {
        if (choice === 'cancel') { emMsg('已取消导出', false); return; }
        postExport(pid, body, choice === 'include');
      });
    } else {
      await postExport(pid, body, true);
    }
  } catch (e) {
    emMsg('导出失败: ' + e.message, false);
  } finally {
    $('#em-go').disabled = false;
  }
};

// ---------- 添加数据 ----------
$('#ann-add').onclick = () => {
  const p = proj(state.ann.project);
  if (!p) { alert('请先选择项目'); return; }
  $('#am-proj').textContent = `${p.name}（${p.format} · ${p.task}）`;
  $('#am-split-field').style.display = p.format === 'yolo' ? '' : 'none';
  $('#am-src').value = '';
  $('#am-format').value = 'auto';
  $('#am-split').value = 'auto';
  $('#am-conflict').value = 'rename';
  $('#am-addcl').checked = true;
  $('#am-msg').style.display = 'none';
  showModal('#amodal', true);
  $('#am-src').focus();
};
$('#am-cancel').onclick = () => showModal('#amodal', false);
function amMsg(text, ok) {
  const el = $('#am-msg');
  el.style.display = '';
  el.className = 'hint ' + (ok ? 'msg-ok' : 'err');
  el.textContent = text;
}
$('#am-go').onclick = async () => {
  const pid = state.ann.project;
  const body = {
    source_dir: $('#am-src').value.trim(),
    source: $('#am-format').value,
    split: $('#am-split').value,
    on_conflict: $('#am-conflict').value,
    add_classes: $('#am-addcl').checked,
  };
  if (!body.source_dir) { amMsg('请填写数据文件夹', false); return; }
  $('#am-go').disabled = true;
  amMsg('导入中…', true);
  try {
    const r = await fetch(`/api/projects/${encodeURIComponent(pid)}/import`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) { amMsg(d.error || '导入失败', false); return; }
    const parts = [`导入 ${d.imported} 张`];
    if (d.skipped) parts.push(`跳过 ${d.skipped} 张`);
    if (d.classes_added && d.classes_added.length) parts.push('新增类别: ' + d.classes_added.join(', '));
    if (d.warnings && d.warnings.length) parts.push(d.warnings.slice(0, 3).join('；'));
    amMsg(parts.join(' · '), !(d.warnings && d.warnings.length));
    await loadProjects(pid);
    $('#ann-project').value = pid;
    if (state.ann.view === 'labels') state.ann.lbl.offset = 0;
    refreshCurrent();
  } catch (e) {
    amMsg('导入失败: ' + e.message, false);
  } finally {
    $('#am-go').disabled = false;
  }
};

// ---------- 项目设置 ----------
const PM = { mode: 'edit', id: null };
function showModal(sel, on) { $(sel).style.display = on ? 'flex' : 'none'; }
function pmMsg(text, ok) {
  const el = $('#pm-msg');
  el.style.display = '';
  el.className = 'hint ' + (ok ? 'msg-ok' : 'err');
  el.textContent = text;
}
$('#ann-settings').onclick = () => openSettings(state.ann.project);
$('#ann-new').onclick = () => openSettings(null);
$('#pm-cancel').onclick = () => showModal('#pmodal', false);
$('#pm-format').onchange = syncFormatFields;

function syncFormatFields() {
  // LabelMe 也允许单独的标注目录，因此始终显示
  $('#pm-label-field').style.display = '';
}

$('#pm-classes-detect').onclick = async () => {
  const path = $('#pm-image').value.trim();
  if (!path) { pmMsg('请先填写图片目录', false); return; }
  const r = await fetch('/api/dataset/inspect?path=' + encodeURIComponent(path));
  const d = await r.json();
  if (!r.ok) { pmMsg(d.error || '读取失败', false); return; }
  if (!d.classes || !d.classes.length) {
    pmMsg('没有在 data.yaml / classes.txt 中找到类别', false);
    return;
  }
  $('#pm-classes').value = d.classes.join(', ');
  pmMsg(`已读取 ${d.classes.length} 个类别: ${d.classes.join(', ')}`, true);
};

let pmDetectPath = '';
let pmDetectSeq = 0;

async function autoFillProject(manual) {
  const path = $('#pm-image').value.trim();
  if (!path) {
    if (manual) pmMsg('请先填写图片目录', false);
    return;
  }
  if (!manual && path === pmDetectPath) return;
  const seq = ++pmDetectSeq;
  try {
    const r = await fetch('/api/dataset/inspect?path=' + encodeURIComponent(path));
    const d = await r.json();
    if (seq !== pmDetectSeq) return;   // 目录快速变更时丢弃旧响应
    if (!r.ok) {
      if (manual) pmMsg(d.error || '识别失败', false);
      return;
    }
    if (d.source === 'labelme' || d.source === 'yolo') {
      $('#pm-format').value = d.source;
      if (d.task) $('#pm-task').value = d.task;
      if (d.source === 'yolo') {
        $('#pm-label').value = d.label_dir || '';
        $('#pm-yaml').value = d.data_yaml || '';
      } else if (d.label_dir) {
        $('#pm-label').value = d.label_dir;
      }
      if (d.classes && d.classes.length) $('#pm-classes').value = d.classes.join(', ');
      syncFormatFields();
      pmDetectPath = path;
      pmMsg(`已自动识别：${d.source}${d.task ? ' · 任务 ' + d.task : ''}` +
        `${d.label_dir ? ' · 标注目录已填' : ''}` +
        `${d.data_yaml ? ' · data.yaml 已填' : ''}` +
        `${d.classes && d.classes.length ? ' · 类别 ' + d.classes.join(', ') : ''}`, true);
    } else if (d.source) {
      pmMsg(`检测到 ${d.source} 格式，请先在「数据整理」页转换为 LabelMe / YOLO`, false);
    } else if (manual) {
      pmMsg('未识别到已知格式', false);
    }
  } catch (e) {
    if (manual) pmMsg('识别失败: ' + e.message, false);
  }
}

$('#pm-detect').onclick = () => autoFillProject(true);
$('#pm-image').addEventListener('change', () => autoFillProject(false));
$('#pm-image').addEventListener('keydown', e => {
  if (e.key === 'Enter') { e.preventDefault(); autoFillProject(false); }
});

async function openSettings(id) {
  PM.mode = id ? 'edit' : 'new';
  PM.id = id || null;
  pmDetectPath = '';
  pmDetectSeq += 1;          // 取消上一次尚未返回的自动识别
  const isNew = !id;
  $('#pm-title').textContent = isNew ? '新建项目' : '项目设置';
  $('#pm-id').disabled = !isNew;
  $('#pm-delete').style.display = isNew ? 'none' : '';
  $('#pm-id').value = ''; $('#pm-name').value = ''; $('#pm-classes').value = '';
  $('#pm-image').value = ''; $('#pm-label').value = ''; $('#pm-yaml').value = '';
  $('#pm-weights').value = '';
  $('#pm-task').value = 'segment'; $('#pm-format').value = 'labelme';
  $('#pm-msg').style.display = 'none';
  syncFormatFields();
  if (!isNew) {
    const r = await fetch(`/api/projects/${encodeURIComponent(id)}/config`);
    const d = await r.json();
    if (!r.ok) { alert(d.error || '读取配置失败'); return; }
    $('#pm-id').value = d.id;
    $('#pm-name').value = d.name || '';
    $('#pm-task').value = d.task;
    $('#pm-format').value = d.format;
    $('#pm-classes').value = (d.classes || []).join(', ');
    $('#pm-image').value = d.image_dir || '';
    $('#pm-label').value = d.label_dir || '';
    $('#pm-yaml').value = d.data_yaml || '';
    $('#pm-weights').value = (d.weights_roots || []).join('\n');
    syncFormatFields();
    const st = d.stats || {};
    const warns = d.warnings || [];
    pmMsg(warns.length ? warns.join('；') :
      `当前：${st.image_count ?? 0} 张图片，${st.labeled_count ?? 0} 张有标注`,
      warns.length === 0);
  }
  showModal('#pmodal', true);
  $('#pm-image').focus();
}

$('#pm-delete').onclick = async () => {
  if (PM.mode !== 'edit' || !PM.id) return;
  const p = proj(PM.id);
  const name = p ? p.name : PM.id;
  if (!confirm(`确定删除项目「${name}」？\n\n只会从项目列表移除，不会删除任何数据集/标注文件。`)) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(PM.id)}`, { method: 'DELETE' });
  const d = await r.json();
  if (!r.ok) { pmMsg(d.error || '删除失败', false); return; }
  showModal('#pmodal', false);
  await loadProjects();
  const pid = $('#ann-project').value;
  if (!pid) {
    state.ann.project = null;
    $('#ann-grid').innerHTML = '';
    $('#ann-count').textContent = '暂无项目';
    $('#lbl-body').innerHTML = '';
    $('#lbl-stats').textContent = '';
    $('#lbl-chips').innerHTML = '';
    $('#lbl-count').textContent = '';
  } else {
    state.ann.project = pid;
    state.ann.offset = 0; state.ann.lbl.offset = 0;
    refreshCurrent();
  }
  loadModels();
};

$('#pm-save').onclick = async () => {
  const body = {
    name: $('#pm-name').value.trim(),
    task: $('#pm-task').value,
    format: $('#pm-format').value,
    classes: $('#pm-classes').value,
    image_dir: $('#pm-image').value,
    label_dir: $('#pm-label').value,
    data_yaml: $('#pm-yaml').value,
    weights_roots: $('#pm-weights').value,
  };
  if (!body.image_dir.trim()) { pmMsg('图片目录不能为空', false); return; }
  let url = '/api/projects', pid = PM.id;
  if (PM.mode === 'new') {
    pid = $('#pm-id').value.trim();
    if (!pid) { pmMsg('项目 ID 不能为空', false); return; }
    body.id = pid;
  } else {
    url = `/api/projects/${encodeURIComponent(PM.id)}/config`;
  }
  $('#pm-save').disabled = true;
  try {
    const r = await fetch(url, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
    const d = await r.json();
    if (!r.ok) { pmMsg(d.error || '保存失败', false); return; }
    const st = d.stats || {};
    const warnings = d.warnings || [];
    pmMsg(`已保存：找到 ${st.image_count ?? 0} 张图片，${st.labeled_count ?? 0} 张有标注` +
      (warnings.length ? ' ⚠ ' + warnings.join('；') : ''), warnings.length === 0);
    // 新建成功后立即切到编辑模式：若因警告保持弹窗，再次保存会更新而不是重复新建
    if (PM.mode === 'new') {
      PM.mode = 'edit';
      PM.id = pid;
      $('#pm-id').disabled = true;
      $('#pm-title').textContent = '项目设置';
      $('#pm-delete').style.display = '';
    }
    await loadProjects(pid);
    $('#ann-project').value = pid;
    loadAnnProject();
    loadModels();
    if (!warnings.length) setTimeout(() => showModal('#pmodal', false), 900);
  } catch (e) {
    pmMsg('保存失败: ' + e.message, false);
  } finally {
    $('#pm-save').disabled = false;
  }
};

// ---------- 目录浏览 ----------
const FS = { target: null, path: '', parent: null, ext: '' };
document.querySelectorAll('[data-browse]').forEach(b =>
  b.onclick = () => openBrowse(b.dataset.browse, b.dataset.ext || ''));
$('#fs-go').onclick = () => fsGo($('#fs-path').value.trim());
$('#fs-up').onclick = () => fsGo(FS.parent || '');
$('#fs-cancel').onclick = () => showModal('#fmodal', false);
$('#fs-mkdir').onclick = async () => {
  if (FS.ext) return;
  if (!FS.path) { alert('请先进入一个磁盘或目录'); return; }
  const name = window.prompt('新建文件夹名称', '新建文件夹');
  if (name === null) return;
  const nm = name.trim();
  if (!nm) return;
  const r = await fetch('/api/fs/mkdir', {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ path: FS.path, name: nm }),
  });
  const d = await r.json();
  if (!r.ok) { alert(d.error || '创建失败'); return; }
  await fsGo(d.path);   // 创建后直接进入该目录
};
$('#fs-pick').onclick = () => {
  if (FS.target && $('#fs-path').value.trim()) {
    const el = $('#' + FS.target);
    el.value = $('#fs-path').value.trim();
    el.dispatchEvent(new Event('change', { bubbles: true }));
  }
  showModal('#fmodal', false);
};

async function openBrowse(target, ext) {
  FS.target = target;
  FS.ext = ext || '';
  $('#fs-title').textContent = FS.ext ? `选择文件（${FS.ext}）` : '选择目录';
  $('#fs-pick').style.display = FS.ext ? 'none' : '';
  $('#fs-mkdir').style.display = FS.ext ? 'none' : '';
  let cur = $('#' + target).value.trim();
  // 输入框里已经是目标文件时，直接打开它所在目录
  if (FS.ext && cur) {
    const lower = cur.toLowerCase();
    if (FS.ext.split(',').some(e => lower.endsWith(e.trim().toLowerCase()))) {
      cur = cur.replace(/[\\/][^\\/]*$/, '');
    }
  }
  await fsGo(cur);
  showModal('#fmodal', true);
}

async function fsGo(path) {
  const parts = [];
  if (path) parts.push('path=' + encodeURIComponent(path));
  if (FS.ext) parts.push('ext=' + encodeURIComponent(FS.ext));
  const r = await fetch('/api/fs/list' + (parts.length ? '?' + parts.join('&') : ''));
  const d = await r.json();
  if (!r.ok) { $('#fs-info').textContent = d.error || '无法读取目录'; return; }
  FS.path = d.path || '';
  FS.parent = d.parent || null;
  $('#fs-path').value = FS.path;
  const dirs = d.dirs || [], files = d.files || [];
  $('#fs-info').textContent = d.is_root
    ? '选择磁盘'
    : `当前目录 · 子目录 ${dirs.length}` +
      (FS.ext ? ` · 匹配文件 ${files.length}` : ` · 图片 ${d.image_count ?? 0}`);
  const list = $('#fs-list');
  list.innerHTML = '';
  if (!dirs.length && !files.length) {
    const el = document.createElement('div');
    el.className = 'fs-item fs-empty';
    el.textContent = FS.ext ? '（没有匹配文件）' : '（没有子目录）';
    list.appendChild(el);
  }
  dirs.forEach(x => {
    const el = document.createElement('div');
    el.className = 'fs-item';
    el.textContent = x.name;
    el.onclick = () => fsGo(x.path);
    list.appendChild(el);
  });
  files.forEach(x => {
    const el = document.createElement('div');
    el.className = 'fs-item fs-file';
    el.textContent = x.name;
    el.title = x.path;
    // 点击文件直接填入目标输入框并关闭
    el.onclick = () => {
      if (FS.target) $('#' + FS.target).value = x.path;
      showModal('#fmodal', false);
    };
    list.appendChild(el);
  });
}
