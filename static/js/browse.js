import { $ } from './utils.js';
import { showModal } from './ui.js';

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
