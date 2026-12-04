import { $ } from './utils.js';
import { state, proj } from './state.js';
import { showModal, renderRollingLog } from './ui.js';
import { createPoller } from './polling.js';

const convertPoller = createPoller({ interval: 600, onTick: convertTick });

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
    if (s.classes_generic) {
      const names = (s.classes && s.classes.length) ? s.classes.join(', ') : '（空）';
      const go = confirm(
        `没有读取到类别名（来源 data.yaml / classes.txt / 所属项目均未提供），` +
        `当前会使用占位名：${names}\n\n` +
        `建议先在上方「类别」填写真实类别（逗号分隔）再开始整理，` +
        `否则训练出的模型类名会和项目类别对不上。\n\n仍然继续吗？`);
      if (!go) {
        $('#cv-status').textContent = '已取消，请填写类别后重试';
        return;
      }
    }
    // 类别留空时，把扫描出的类别回填到输入框，转换时就用这一份
    if (!body.classes.trim() && s.classes && s.classes.length) {
      body.classes = s.classes.join(',');
      $('#cv-classes').value = body.classes;
    }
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

async function convertTick({ isCurrent }) {
  let s;
  try {
    s = await (await fetch('/api/dataset/status')).json();
  } catch (e) { return; }
  if (!isCurrent()) return;
  const p = s.progress || {};
    $('#cv-dot').className = 'dot' + (s.running ? ' running' : '');
    $('#cv-status').textContent = s.running
      ? `整理中 ${p.done || 0}/${p.total || 0}`
      : (s.error ? '失败' : (s.stopped ? '已停止' : (s.result ? '完成' : '空闲')));
    $('#cv-bar').style.width = (p.total ? Math.round(100 * (p.done || 0) / p.total) : 0) + '%';
    const logs = s.logs || [];
    if (logs.length) renderRollingLog($('#cv-log'), logs, s.log_start ?? 0);
    if (!s.running) {
      convertPoller.stop();
      if (s.error) $('#cv-err').textContent = s.error;
      if (s.result) showConvertResult(s.result);
    }
}

function pollConvert() { convertPoller.start(); }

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
  const el = document.createElement('div');
  el.textContent = '\n' + lines.join('\n');
  box.appendChild(el);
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

