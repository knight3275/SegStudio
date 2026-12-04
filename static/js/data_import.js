import { $ } from './utils.js';
import { state, proj } from './state.js';
import { loadProjects } from './projects.js';
import { refreshCurrent } from './annotate.js';
import { showModal } from './ui.js';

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
