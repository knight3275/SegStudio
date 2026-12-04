import { $ } from './utils.js';
import { state, proj } from './state.js';
import { loadProjects } from './projects.js';
import { loadModels } from './models.js';
import { refreshCurrent, loadAnnProject } from './annotate.js';
import { showModal } from './ui.js';

// ---------- 项目设置 ----------
const PM = { mode: 'edit', id: null };
function pmMsg(text, ok) {
  const el = $('#pm-msg');
  el.style.display = '';
  el.className = 'hint ' + (ok ? 'msg-ok' : 'err');
  el.textContent = text;
}
$('#ann-settings').onclick = () => openSettings(state.ann.project);
$('#ann-new').onclick = () => openSettings(null);
$('#pm-cancel').onclick = () => showModal('#pmodal', false);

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
  $('#pm-migrate-review').style.display = isNew ? 'none' : '';
  $('#pm-id').value = ''; $('#pm-name').value = ''; $('#pm-classes').value = '';
  $('#pm-image').value = ''; $('#pm-label').value = ''; $('#pm-yaml').value = '';
  $('#pm-weights').value = '';
  $('#pm-task').value = 'segment'; $('#pm-format').value = 'labelme';
  $('#pm-msg').style.display = 'none';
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
    const st = d.stats || {};
    const warns = d.warnings || [];
    pmMsg(warns.length ? warns.join('；') :
      `当前：${st.image_count ?? 0} 张图片，${st.labeled_count ?? 0} 张有标注`,
      warns.length === 0);
  }
  showModal('#pmodal', true);
  $('#pm-image').focus();
}

$('#pm-migrate-review').onclick = async () => {
  if (PM.mode !== 'edit' || !PM.id) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(PM.id)}/review_migrate`,
                        { method: 'POST' });
  const d = await r.json();
  if (!r.ok) { pmMsg(d.error || '迁移失败', false); return; }
  pmMsg(d.migrated ? `已迁移 ${d.migrated} 条旧版待审阅记录` : '没有需要迁移的旧版记录', true);
  if (d.migrated) refreshCurrent();
};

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
