import { $, qs, esc } from './utils.js';
import { state, proj } from './state.js';
import { loadModels } from './models.js';

// ---------- 标注：列表 ----------
$('#ann-project').onchange = () => {
  state.ann.project = $('#ann-project').value;
  state.ann.offset = 0;
  state.ann.lbl.offset = 0; state.ann.lbl.class = ''; state.ann.lbl.q = '';
  state.ed.session += 1;      // 切换项目后，旧项目的翻页响应必须失效
  state.ed.pageReq += 1;
  $('#lbl-q').value = '';
  clearManageSelection();
  refreshCurrent();
};
$('#ann-split').onchange = () => {
  state.ann.split = $('#ann-split').value;
  state.ann.offset = 0; state.ann.lbl.offset = 0;
  clearManageSelection();
  refreshCurrent();
};
$('#ann-pending').onchange = () => {
  state.ann.pending = $('#ann-pending').checked;
  state.ann.offset = 0;
  clearManageSelection();
  refreshCurrent();
};
$('#ann-prev').onclick = () => { state.ann.offset = Math.max(0, state.ann.offset - state.ann.limit); loadAnnImages(); };
$('#ann-next').onclick = () => { if (state.ann.offset + state.ann.limit < state.ann.total) { state.ann.offset += state.ann.limit; loadAnnImages(); } };
function refreshAll() {
  $('#ann-count').textContent = '刷新中…';
  $('#lbl-count').textContent = '刷新中…';
  refreshCurrent(true);       // force=1：让服务端重建列表/标签/缩略图缓存
  loadModels();               // 同时刷新本地权重列表（训练页 / AI 标注）
}
$('#ann-refresh').onclick = refreshAll;
$('#view-grid').onclick = () => setView('grid');
$('#view-labels').onclick = () => setView('labels');

function setView(v) {
  state.ann.view = v;
  $('#grid-view').style.display = v === 'grid' ? '' : 'none';
  $('#label-view').style.display = v === 'labels' ? '' : 'none';
  $('#view-grid').classList.toggle('on', v === 'grid');
  $('#view-labels').classList.toggle('on', v === 'labels');
  refreshCurrent();
}
function requestEditor(rel) {
  window.dispatchEvent(new CustomEvent('seg:open-editor', { detail: { rel } }));
}
export function refreshCurrent(force = false) {
  if (state.ann.view === 'labels') loadLabels(force); else loadAnnImages(force);
}
export function loadAnnProject() {
  state.ann.project = $('#ann-project').value;
  const p = proj(state.ann.project);
  const splitSel = $('#ann-split');
  splitSel.style.display = (p && p.format === 'yolo') ? '' : 'none';
  refreshCurrent();
}
function loadAnnImages(force = false) {
  const id = state.ann.project, split = state.ann.split;
  const token = ++state.ann.imgToken;
  fetch(`/api/projects/${id}/images?${qs({split, offset: state.ann.offset, limit: state.ann.limit, pending: state.ann.pending ? 1 : '', refresh: force ? 1 : ''})}`)
    .then(r => r.json()).then(d => {
      if (token !== state.ann.imgToken) return;   // 忽略过期响应
      state.ann.total = d.total;
      state.ann.navGrid = { kind: 'grid', items: d.images.map(x => x.rel), index: -1,
                            offset: state.ann.offset, limit: state.ann.limit, total: d.total,
                            project: id, split, pending: state.ann.pending };
      const grid = $('#ann-grid');
      const manage = state.manage.on, sel = state.manage.selected;
      const thumbVer = d.version ?? 0;   // 缓存版本变化时换 URL，保证缩略图立刻刷新
      grid.innerHTML = d.images.map(im => `
        <div class="cell ${manage && sel.has(im.rel) ? 'sel' : ''} ${im.pending_review ? 'pending' : ''}" data-rel="${encodeURIComponent(im.rel)}">
          ${manage ? `<input type="checkbox" class="pick" ${sel.has(im.rel) ? 'checked' : ''}>` : ''}
          ${im.pending_review ? '<span class="pending-badge">待审阅</span>' : ''}
          <img loading="lazy" src="/api/projects/${id}/thumb?rel=${encodeURIComponent(im.rel)}&v=${thumbVer}">
          <div class="cap">${im.name}${im.has_label?'':' <span class="err">无标注</span>'}</div>
        </div>`).join('');
      grid.querySelectorAll('.cell').forEach(c => {
        c.onclick = () => {
          const rel = decodeURIComponent(c.dataset.rel);
          if (state.manage.on) toggleManage(rel); else requestEditor(rel);
        };
        const chk = c.querySelector('.pick');
        if (chk) chk.onclick = (e) => {
          e.stopPropagation();
          toggleManage(decodeURIComponent(c.dataset.rel));
        };
      });
      $('#ann-count').textContent = `共 ${d.total} 张`;
      $('#ann-page').textContent = `第 ${Math.floor(state.ann.offset/state.ann.limit)+1} / ${Math.max(1, Math.ceil(state.ann.total/state.ann.limit))} 页`;
    });
}

// ---------- 标注：标签总览 ----------
$('#lbl-refresh').onclick = refreshAll;
$('#lbl-prev').onclick = () => {
  const L = state.ann.lbl;
  L.offset = Math.max(0, L.offset - L.limit); loadLabels();
};
$('#lbl-next').onclick = () => {
  const L = state.ann.lbl;
  if (L.offset + L.limit < L.total) { L.offset += L.limit; loadLabels(); }
};
$('#lbl-state').onchange = () => {
  state.ann.lbl.state = $('#lbl-state').value; state.ann.lbl.offset = 0;
  clearManageSelection(); loadLabels();
};
$('#lbl-sort').onchange = () => {
  state.ann.lbl.sort = $('#lbl-sort').value; state.ann.lbl.offset = 0;
  clearManageSelection(); loadLabels();
};
let lblTimer = null;
$('#lbl-q').oninput = () => {
  clearTimeout(lblTimer);
  lblTimer = setTimeout(() => {
    state.ann.lbl.q = $('#lbl-q').value.trim();
    state.ann.lbl.offset = 0;
    clearManageSelection();
    loadLabels();
  }, 300);
};

function loadLabels(force = false) {
  const id = state.ann.project, L = state.ann.lbl;
  const token = ++state.ann.labelToken;
  const params = qs({ state: L.state, 'class': L.class, q: L.q, split: state.ann.split,
                      sort: L.sort, offset: L.offset, limit: L.limit,
                      refresh: force ? 1 : '' });
  fetch(`/api/projects/${id}/labels?${params}`)
    .then(r => r.json()).then(d => {
      if (token !== state.ann.labelToken) return;   // 忽略过期响应
      L.total = d.total;
      state.ann.navLabels = { kind: 'labels', items: d.images.map(x => x.rel), index: -1,
                              offset: L.offset, limit: L.limit, total: d.total,
                              project: id, split: state.ann.split,
                              state: L.state, klass: L.class, q: L.q, sort: L.sort };
      const o = d.overall || {};
      $('#lbl-stats').innerHTML = `图片 <b>${o.images || 0}</b> · 有标注 <b>${o.labeled || 0}</b> · ` +
        `无标注 <b class="${o.unlabeled ? 'err' : ''}">${o.unlabeled || 0}</b> · ` +
        `待审阅 <b class="${o.pending_review ? 'msg-warn' : ''}">${o.pending_review || 0}</b> · ` +
        `标注总数 <b>${o.shapes || 0}</b>`;
      const cc = o.class_counts || {};
      const chips = [`<span class="chip ${L.class ? '' : 'on'}" data-cls="">全部 ${o.shapes || 0}</span>`];
      Object.keys(cc).sort((a, b) => cc[b] - cc[a]).forEach(c => {
        if (!cc[c]) return;
        chips.push(`<span class="chip ${c === L.class ? 'on' : ''}" data-cls="${encodeURIComponent(c)}">${esc(c)} ${cc[c]}</span>`);
      });
      const box = $('#lbl-chips');
      box.innerHTML = chips.join('');
      box.querySelectorAll('.chip').forEach(el => el.onclick = () => {
        const c = el.dataset.cls ? decodeURIComponent(el.dataset.cls) : '';
        L.class = (c && L.class !== c) ? c : '';
        L.offset = 0; loadLabels();
      });
      const body = $('#lbl-body');
      if (!d.images.length) {
        body.innerHTML = '<tr><td colspan="5" style="color:var(--muted)">没有匹配的数据</td></tr>';
      } else {
        body.innerHTML = d.images.map(im => {
          const tags = Object.entries(im.classes || {})
            .map(([c, n]) => `<span class="tag">${esc(c)} × ${n}</span>`).join('') ||
            '<span style="color:var(--muted)">—</span>';
          const picked = state.manage.on && state.manage.selected.has(im.rel);
          return `<tr data-rel="${encodeURIComponent(im.rel)}" title="${esc(im.rel)}"
            class="${picked ? 'sel' : ''}" style="cursor:pointer">
            <td class="mg-col" style="display:${state.manage.on ? '' : 'none'}">
              <input type="checkbox" class="pick" ${picked ? 'checked' : ''}>
            </td>
            <td>${esc(im.name)}${im.pending_review
              ? ' <span class="tag" style="color:var(--warn);border-color:var(--warn)">待审阅</span>'
              : ''}</td>
            <td>${im.split || '—'}</td>
            <td>${im.has_label ? im.shapes : '<span class="err">无标注</span>'}</td>
            <td>${tags}</td>
            <td><button class="btn tool" data-edit="${encodeURIComponent(im.rel)}">编辑</button></td>
          </tr>`;
        }).join('');
        body.querySelectorAll('tr[data-rel]').forEach(tr => {
          tr.onclick = () => {
            const rel = decodeURIComponent(tr.dataset.rel);
            if (state.manage.on) toggleManage(rel); else requestEditor(rel);
          };
          const chk = tr.querySelector('.pick');
          if (chk) chk.onclick = (e) => {
            e.stopPropagation();
            toggleManage(decodeURIComponent(tr.dataset.rel));
          };
        });
      }
      $('#lbl-count').textContent = `共 ${d.total} 条`;
      $('#lbl-page').textContent = `第 ${Math.floor(L.offset / L.limit) + 1} / ${Math.max(1, Math.ceil(d.total / L.limit))} 页`;
    });
}

// ---------- 批量管理 ----------
function updateManageCount() {
  const n = state.manage.selected.size;
  $('#mg-count').textContent = `已选 ${n}`;
  ['#mg-review', '#mg-del-img', '#mg-del-lbl', '#mg-del-both'].forEach(s => { $(s).disabled = n === 0; });
}
function setManage(on) {
  state.manage.on = on;
  if (!on) state.manage.selected.clear();
  $('#ann-manage').classList.toggle('on', on);
  $('#manage-bar').style.display = on ? '' : 'none';
  document.querySelectorAll('.mg-col').forEach(el => { el.style.display = on ? '' : 'none'; });
  updateManageCount();
  refreshCurrent();
}
function clearManageSelection() {
  if (!state.manage.on) return;
  state.manage.selected.clear();
  updateManageCount();
}
function toggleManage(rel) {
  const s = state.manage.selected;
  if (s.has(rel)) s.delete(rel); else s.add(rel);
  const enc = encodeURIComponent(rel);
  document.querySelectorAll(`.cell[data-rel="${enc}"]`).forEach(c => {
    c.classList.toggle('sel', s.has(rel));
    const chk = c.querySelector('.pick'); if (chk) chk.checked = s.has(rel);
  });
  document.querySelectorAll(`#lbl-body tr[data-rel="${enc}"]`).forEach(tr => {
    tr.classList.toggle('sel', s.has(rel));
    const chk = tr.querySelector('.pick'); if (chk) chk.checked = s.has(rel);
  });
  updateManageCount();
}
async function fetchFilteredRels() {
  const id = state.ann.project;
  if (!id) return [];
  if (state.ann.view === 'labels') {
    const L = state.ann.lbl;
    const params = qs({ state: L.state, 'class': L.class, q: L.q,
                        split: state.ann.split, sort: L.sort, all: 1 });
    const d = await (await fetch(`/api/projects/${id}/labels?${params}`)).json();
    return d.rels || [];
  }
  const params = qs({ split: state.ann.split,
                      pending: state.ann.pending ? 1 : '', all: 1 });
  const d = await (await fetch(`/api/projects/${id}/images?${params}`)).json();
  return d.rels || [];
}
async function selectAllFiltered() {
  const rels = await fetchFilteredRels();
  state.manage.selected = new Set(rels);
  updateManageCount();
  refreshCurrent();
}
async function invertSelection() {
  const rels = await fetchFilteredRels();
  const cur = state.manage.selected;
  state.manage.selected = new Set(rels.filter(r => !cur.has(r)));
  updateManageCount();
  refreshCurrent();
}
async function deleteSelected(target) {
  const rels = [...state.manage.selected];
  if (!rels.length) return;
  const what = target === 'images' ? '图片（标签保留）'
    : target === 'labels' ? '标签文件（图片保留）' : '图片和标签';
  if (!confirm(`确定删除选中的 ${rels.length} 项${what}？\n\n此操作不可恢复。`)) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(state.ann.project)}/delete`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rels, target }) });
  const d = await r.json();
  if (!r.ok) { alert(d.error || '删除失败'); return; }
  state.manage.selected.clear();
  state.ann.offset = 0; state.ann.lbl.offset = 0;
  updateManageCount();
  refreshCurrent();
  const extra = (d.missing_images || d.missing_labels)
    ? `\n不存在：图片 ${d.missing_images}，标签 ${d.missing_labels}` : '';
  const skipped = (d.skipped && d.skipped.length) ? `\n跳过 ${d.skipped.length} 项` : '';
  alert(`已删除：图片 ${d.deleted_images}，标签 ${d.deleted_labels}${extra}${skipped}`);
}

$('#ann-manage').onclick = () => setManage(!state.manage.on);
$('#mg-all').onclick = selectAllFiltered;
$('#mg-invert').onclick = invertSelection;
$('#mg-clear').onclick = () => { clearManageSelection(); refreshCurrent(); };
$('#mg-review').onclick = async () => {
  const rels = [...state.manage.selected];
  if (!rels.length) return;
  const r = await fetch(`/api/projects/${encodeURIComponent(state.ann.project)}/review`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ rels }) });
  const d = await r.json();
  if (!r.ok) { alert(d.error || '操作失败'); return; }
  state.manage.selected.clear();
  updateManageCount();
  refreshCurrent();
  alert(`已标记 ${d.reviewed} 张为已审阅`);
};
$('#mg-del-img').onclick = () => deleteSelected('images');
$('#mg-del-lbl').onclick = () => deleteSelected('labels');
$('#mg-del-both').onclick = () => deleteSelected('both');
updateManageCount();

