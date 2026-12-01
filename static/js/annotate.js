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
      grid.innerHTML = d.images.map(im => `
        <div class="cell ${manage && sel.has(im.rel) ? 'sel' : ''} ${im.pending_review ? 'pending' : ''}" data-rel="${encodeURIComponent(im.rel)}">
          ${manage ? `<input type="checkbox" class="pick" ${sel.has(im.rel) ? 'checked' : ''}>` : ''}
          ${im.pending_review ? '<span class="pending-badge">待审阅</span>' : ''}
          <img loading="lazy" src="/api/projects/${id}/thumb?rel=${encodeURIComponent(im.rel)}">
          <div class="cap">${im.name}${im.has_label?'':' <span class="err">无标注</span>'}</div>
        </div>`).join('');
      grid.querySelectorAll('.cell').forEach(c => {
        c.onclick = () => {
          const rel = decodeURIComponent(c.dataset.rel);
          if (state.manage.on) toggleManage(rel); else openEditor(rel);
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
            if (state.manage.on) toggleManage(rel); else openEditor(rel);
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

// ---------- 标注：编辑器 ----------
async function openEditor(rel, nav = null) {
  const isEntry = !nav;
  if (isEntry) {
    // 重新进入编辑器：使旧翻页请求和旧编辑会话失效
    state.ed.session += 1;
    state.ed.pageReq += 1;
  }
  // 从列表进入时绑定一次；编辑器内部切图/翻页沿用同一导航对象
  const boundNav = nav ||
    (state.ann.view === 'labels' ? state.ann.navLabels : state.ann.navGrid);
  const id = isEntry ? state.ann.project : ((boundNav && boundNav.project) || state.ann.project);
  const p = proj(id);
  if (!p) return;
  state.ed.project = id; state.ed.rel = rel; state.ed.classes = p.classes; state.ed.undo = [];
  const token = ++state.ed.token;          // 防止快速切图时旧图片回调覆盖新状态
  state.ed.nav = boundNav;
  if (boundNav) boundNav.index = boundNav.items.indexOf(rel);
  $('#gallery').style.display = 'none'; $('#editor').style.display = 'block';
  $('#ed-class').innerHTML = p.classes.map(c => `<option>${c}</option>`).join('');
  $('#ed-legend').innerHTML = p.classes.map(c =>
    `<div class="row"><span class="swatch" style="background:rgb(${classColor(c)})"></span>${c}</div>`).join('');
  const img = new Image();
  img.onload = async () => {
    if (token !== state.ed.token) return;
    state.ed.img = img; state.ed.width = img.naturalWidth; state.ed.height = img.naturalHeight;
    const canvas = $('#ed-canvas');
    const maxDim = 1800;
    state.ed.scaleDown = Math.min(1, maxDim / Math.max(img.naturalWidth, img.naturalHeight));
    canvas.width = Math.round(img.naturalWidth * state.ed.scaleDown);
    canvas.height = Math.round(img.naturalHeight * state.ed.scaleDown);
    const ann = await (await fetch(`/api/projects/${id}/annotation?rel=${encodeURIComponent(rel)}`)).json();
    if (token !== state.ed.token) return;
    state.ed.shapes = ann.shapes; state.ed.width = ann.width; state.ed.height = ann.height;
    if (ann.width && state.ed.scaleDown === 1) {
      // 若图片已缩放，保持 image 自然尺寸为准
    }
    $('#ed-info').textContent = `${ann.pending_review ? '【待审阅】' : ''}` +
      `${rel} · ${ann.width}×${ann.height} · ${ann.shapes.length} 个标注`;
    setMode('select'); redraw();
  };
  img.src = `/api/projects/${id}/image?rel=${encodeURIComponent(rel)}`;
}
$('#ed-back').onclick = () => {
  state.ed.session += 1;      // 使在途翻页/图像请求失效
  state.ed.pageReq += 1;
  $('#editor').style.display = 'none';
  $('#gallery').style.display = 'block';
  refreshCurrent();
};

// 编辑器内 ←/→ 切换上一张/下一张（跨页自动翻页）
async function fetchPage(kind, offset, nav) {
  const id = nav.project;
  if (kind === 'labels') {
    const params = qs({ state: nav.state, 'class': nav.klass, q: nav.q,
                        split: nav.split, sort: nav.sort,
                        offset, limit: nav.limit });
    const d = await (await fetch(`/api/projects/${id}/labels?${params}`)).json();
    return (d.images || []).map(x => x.rel);
  }
  const params = qs({ split: nav.split, pending: nav.pending ? 1 : '',
                      offset, limit: nav.limit });
  const d = await (await fetch(`/api/projects/${id}/images?${params}`)).json();
  return (d.images || []).map(x => x.rel);
}

async function stepImage(delta) {
  if ($('#editor').style.display === 'none') return;
  const nav = state.ed.nav ||
    (state.ann.view === 'labels' ? state.ann.navLabels : state.ann.navGrid);
  if (!nav || !nav.items.length) return;
  if (nav.project && state.ann.project !== nav.project) return;
  const session = state.ed.session;
  const req = ++state.ed.pageReq;   // 每次切图都使更早的跨页请求失效
  let idx = nav.index;
  if (idx < 0) idx = nav.items.indexOf(state.ed.rel);
  if (idx < 0) return;
  const target = idx + delta;
  if (target >= 0 && target < nav.items.length) {
    nav.index = target;
    openEditor(nav.items[target], nav);
    return;
  }

  const fetchAfterCheck = (items, offset, index) => {
    if (state.ed.session !== session || state.ed.pageReq !== req) return;
    if (state.ed.nav !== nav) return;
    if ($('#editor').style.display === 'none') return;
    if (nav.project && state.ann.project !== nav.project) return;
    if (!items.length) return;
    nav.items = items;
    nav.index = index;
    nav.offset = offset;
    if (nav.kind === 'labels') state.ann.lbl.offset = offset;
    else state.ann.offset = offset;
    openEditor(items[index], nav);
  };

  if (delta > 0 && nav.offset + nav.limit < nav.total) {
    const offset = nav.offset + nav.limit;
    const items = await fetchPage(nav.kind, offset, nav);
    fetchAfterCheck(items, offset, 0);
  } else if (delta < 0 && nav.offset > 0) {
    const offset = Math.max(0, nav.offset - nav.limit);
    const items = await fetchPage(nav.kind, offset, nav);
    fetchAfterCheck(items, offset, items.length - 1);
  }
}

function classColor(label) {
  const pal = [[0,200,80],[255,120,0],[0,120,255],[255,0,200],[200,200,0],[120,0,255]];
  const i = state.ed.classes.indexOf(label);
  const c = pal[(i >= 0 ? i : (label.length % pal.length)) % pal.length];
  return c.join(',');
}
function rgb(color) { return `rgb(${color})`; }

function setMode(m) {
  state.ed.mode = m; state.ed.selected = null; state.ed.activeVertex = null;
  state.ed.hoverVertex = null; state.ed.draft = [];
  document.querySelectorAll('[data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === m));
  $('#ed-canvas').style.cursor = m === 'select' ? 'default' : 'crosshair';
}
document.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => setMode(b.dataset.tool));
$('#ed-undo').onclick = undo;
$('#ed-save').onclick = saveEditor;
$('#ed-class').onchange = () => {};

function undo() {
  if (state.ed.undo.length) { state.ed.shapes = state.ed.undo.pop(); state.ed.selected = null; redraw(); }
}
function pushUndo() { state.ed.undo.push(JSON.parse(JSON.stringify(state.ed.shapes))); if (state.ed.undo.length > 50) state.ed.undo.shift(); }

function redraw() {
  const c = $('#ed-canvas'), ctx = c.getContext('2d'), s = state.ed.scaleDown;
  ctx.clearRect(0, 0, c.width, c.height);
  if (state.ed.img) ctx.drawImage(state.ed.img, 0, 0, c.width, c.height);
  state.ed.shapes.forEach((sh, i) => drawShape(ctx, sh, s, i === state.ed.selected, i));
  if (state.ed.draft.length) {
    ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.setLineDash([6, 4]);
    ctx.beginPath();
    const d = state.ed.draft;
    if (d.length === 1 && d[0] && d[0].type === 'rect') {
      // 矩形拖拽预览
      const [a, b] = d[0].points.map(p => [p[0]*s, p[1]*s]);
      ctx.rect(Math.min(a[0], b[0]), Math.min(a[1], b[1]),
               Math.abs(b[0] - a[0]), Math.abs(b[1] - a[1]));
    } else {
      d.forEach((p, i) => i ? ctx.lineTo(p[0]*s, p[1]*s) : ctx.moveTo(p[0]*s, p[1]*s));
      if (state.ed.mode === 'polygon' && d.length > 1) {
        ctx.lineTo(d[0][0]*s, d[0][1]*s);
      }
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
}
// 统一返回显示用的顶点（矩形补成 4 个角）
function displayPoints(sh) {
  let pts = sh.points.map(p => [p[0], p[1]]);
  if (sh.type === 'rect' && pts.length >= 2) {
    const [x1, y1] = pts[0], [x2, y2] = pts[pts.length - 1];
    pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  }
  return pts;
}

function drawShape(ctx, sh, s, selected, shIndex) {
  const pts = displayPoints(sh).map(p => [p[0]*s, p[1]*s]);
  const color = classColor(sh.label);
  ctx.strokeStyle = rgb(color); ctx.fillStyle = rgb(color); ctx.lineWidth = selected ? 3 : 2;
  ctx.beginPath();
  pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
  if (sh.type !== 'polygon') ctx.closePath();
  if (sh.type === 'polygon') { ctx.globalAlpha = 0.35; ctx.fill(); ctx.globalAlpha = 1; ctx.closePath(); ctx.stroke(); }
  else { ctx.globalAlpha = 0.15; ctx.fill(); ctx.globalAlpha = 1; ctx.stroke(); }
  // 顶点：悬停时绿色外圈+放大；正在拖的顶点黄色
  pts.forEach((p, vi) => {
    const active = selected && state.ed.activeVertex &&
      state.ed.activeVertex.shape === shIndex && state.ed.activeVertex.vertex === vi;
    const hovered = state.ed.hoverVertex &&
      state.ed.hoverVertex.shape === shIndex && state.ed.hoverVertex.vertex === vi;
    const r = active ? 6 : (selected ? 4.5 : 3.5);
    if (hovered) {
      ctx.beginPath();
      ctx.arc(p[0], p[1], r + 4, 0, Math.PI * 2);
      ctx.strokeStyle = '#3ecf8e';
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.lineWidth = selected ? 3 : 2;
    }
    ctx.fillStyle = active ? '#ffd166' : (hovered ? '#3ecf8e' : '#fff');
    ctx.beginPath();
    ctx.arc(p[0], p[1], hovered ? Math.max(r, 6) : r, 0, 7);
    ctx.fill();
  });
  ctx.fillStyle = rgb(color);
  ctx.fillText(sh.label, pts[0][0], Math.max(12, pts[0][1] - 6));
}

function mousePos(e) {
  const c = $('#ed-canvas'), r = c.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width * state.ed.width, (e.clientY - r.top) / r.height * state.ed.height];
}
function pointInShape(x, y, sh) {
  const pts = sh.points;
  if (sh.type === 'rect') {
    const [x1, y1] = [Math.min(pts[0][0], pts[1][0]), Math.min(pts[0][1], pts[1][1])];
    const [x2, y2] = [Math.max(pts[0][0], pts[1][0]), Math.max(pts[0][1], pts[1][1])];
    return x >= x1 && x <= x2 && y >= y1 && y <= y2;
  }
  let inside = false;
  for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
    const xi = pts[i][0], yi = pts[i][1], xj = pts[j][0], yj = pts[j][1];
    if ((yi > y) !== (yj > y) && x < (xj - xi) * (y - yi) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}
function hitShape(x, y) {
  for (let i = state.ed.shapes.length - 1; i >= 0; i--)
    if (pointInShape(x, y, state.ed.shapes[i])) return i;
  return null;
}
// 顶点命中：阈值按当前显示比例换算，缩小的图也能点中
function vertexRadius() {
  const c = $('#ed-canvas');
  const rw = c.getBoundingClientRect().width || 1;
  return 9 * state.ed.width / rw;
}
function hitVertex(x, y) {
  const rad = vertexRadius();
  for (let i = state.ed.shapes.length - 1; i >= 0; i--) {
    const pts = displayPoints(state.ed.shapes[i]);
    for (let j = 0; j < pts.length; j++) {
      if (Math.hypot(x - pts[j][0], y - pts[j][1]) <= rad) {
        return { shape: i, vertex: j };
      }
    }
  }
  return null;
}
function moveVertex(drag, x, y) {
  const sh = state.ed.shapes[drag.shape];
  const w = state.ed.width, h = state.ed.height;
  x = Math.max(0, Math.min(w, x));
  y = Math.max(0, Math.min(h, y));
  if (sh.type === 'rect') {
    // 用拖拽开始时记录的 4 个角，保证对角点固定不漂移
    const corners = drag.corners || displayPoints(sh);
    const anchorIndex = drag.anchorIndex != null ? drag.anchorIndex : (drag.vertex + 2) % 4;
    const a = corners[anchorIndex];
    sh.points = [[x, y], [a[0], a[1]]];
    // 重排后拖拽点固定是显示顶点 0，同步高亮，避免圈跳到别的角
    drag.vertex = 0;
    if (state.ed.activeVertex) state.ed.activeVertex = { shape: drag.shape, vertex: 0 };
    if (state.ed.hoverVertex) state.ed.hoverVertex = { shape: drag.shape, vertex: 0 };
  } else if (drag.vertex < sh.points.length) {
    sh.points[drag.vertex] = [x, y];
  }
}

const canvas = $('#ed-canvas');
let drag = null;
canvas.addEventListener('mousedown', e => {
  const [x, y] = mousePos(e), mode = state.ed.mode;
  if (mode === 'polygon') {
    const d = state.ed.draft;
    if (d.length > 2 && Math.hypot(x - d[0][0], y - d[0][1]) < 12) { closePolygon(); return; }
    d.push([x, y]); redraw();
  } else if (mode === 'rect') {
    drag = { start: [x, y] };
  } else if (mode === 'select') {
    const v = hitVertex(x, y);
    if (v != null) {
      // 先判断顶点：拖动顶点调整形状
      state.ed.selected = v.shape;
      state.ed.activeVertex = { shape: v.shape, vertex: v.vertex };
      state.ed.hoverVertex = { shape: v.shape, vertex: v.vertex };
      pushUndo();
      drag = { type: 'vertex', shape: v.shape, vertex: v.vertex, last: [x, y] };
      if (state.ed.shapes[v.shape].type === 'rect') {
        drag.corners = displayPoints(state.ed.shapes[v.shape]);
        drag.anchorIndex = (v.vertex + 2) % 4;   // 对角顶点保持不动
      }
      redraw();
      return;
    }
    const h = hitShape(x, y);
    if (h != null) {
      state.ed.selected = h; state.ed.activeVertex = null; state.ed.hoverVertex = null;
      drag = { type: 'shape', shape: h, off: [x, y] };
      pushUndo(); redraw();
    } else {
      state.ed.selected = null; state.ed.activeVertex = null; state.ed.hoverVertex = null; redraw();
    }
  } else if (mode === 'delete') {
    const h = hitShape(x, y);
    if (h != null) { pushUndo(); state.ed.shapes.splice(h, 1); redraw(); }
  }
});
canvas.addEventListener('mousemove', e => {
  const [x, y] = mousePos(e);
  if (drag) {
    if (state.ed.mode === 'rect') {
      state.ed.draft = [{ type: 'rect', label: $('#ed-class').value, points: [drag.start, [x, y]] }];
      redraw();
    } else if (drag.type === 'vertex') {
      moveVertex(drag, x, y);
      drag.last = [x, y];
      redraw();
    } else if (drag.shape != null) {
      const sh = state.ed.shapes[drag.shape];
      const [dx, dy] = [x - drag.off[0], y - drag.off[1]];
      sh.points = sh.points.map(p => [p[0] + dx, p[1] + dy]);
      drag.off = [x, y]; redraw();
    }
  } else if (state.ed.mode === 'polygon' && state.ed.draft.length) {
    redraw(); // 预览线在 redraw 里已画
  } else if (state.ed.mode === 'select') {
    const hit = hitVertex(x, y);
    const hv = hit ? { shape: hit.shape, vertex: hit.vertex } : null;
    const changed = (hv === null) !== (state.ed.hoverVertex === null) ||
      (hv && (!state.ed.hoverVertex ||
        hv.shape !== state.ed.hoverVertex.shape ||
        hv.vertex !== state.ed.hoverVertex.vertex));
    state.ed.hoverVertex = hv;
    canvas.style.cursor = hit ? 'pointer' : 'default';
    if (changed) redraw();
  }
});
canvas.addEventListener('mouseleave', () => {
  if (state.ed.hoverVertex) {
    state.ed.hoverVertex = null;
    redraw();
  }
});
canvas.addEventListener('mouseup', () => {
  if (drag && state.ed.mode === 'rect') {
    if (state.ed.draft.length) {
      const s = state.ed.draft[0];
      const dx = Math.abs(s.points[0][0] - s.points[1][0]);
      const dy = Math.abs(s.points[0][1] - s.points[1][1]);
      if (dx > 2 && dy > 2) {
        pushUndo(); state.ed.shapes.push(s); state.ed.draft = [];
      }
    }
    state.ed.draft = []; redraw();
  }
  drag = null;
  state.ed.activeVertex = null;
});
canvas.addEventListener('dblclick', () => { if (state.ed.mode === 'polygon') closePolygon(); });

function polygonArea(pts) {
  if (pts.length < 3) return 0;
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length];
    s += x1 * y2 - x2 * y1;
  }
  return Math.abs(s) / 2;
}
function closePolygon() {
  if (state.ed.draft.length >= 3 && polygonArea(state.ed.draft) >= 4) {
    pushUndo(); state.ed.shapes.push({ type: 'polygon', label: $('#ed-class').value, points: state.ed.draft });
  }
  state.ed.draft = []; redraw();
}
window.addEventListener('keydown', e => {
  if ($('#editor').style.display === 'none') return;
  const tag = (e.target.tagName || '').toLowerCase();
  const typing = tag === 'input' || tag === 'select' || tag === 'textarea';
  if (e.key === 'ArrowLeft' || e.key === 'ArrowRight') {
    if (typing) return;
    e.preventDefault();
    stepImage(e.key === 'ArrowLeft' ? -1 : 1);
    return;
  }
  if (e.key === 'Enter') { if (state.ed.mode === 'polygon') closePolygon(); }
  else if (e.key === 'Escape') { state.ed.draft = []; drag = null; redraw(); }
  else if (e.key === 'Delete' || e.key === 'Backspace') {
    if (state.ed.selected != null) { pushUndo(); state.ed.shapes.splice(state.ed.selected, 1); state.ed.selected = null; redraw(); }
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); saveEditor(); }
  else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 's') {
    if (typing) return;
    e.preventDefault();
    saveEditor();
  }
});

async function saveEditor() {
  const body = { shapes: state.ed.shapes, width: state.ed.width, height: state.ed.height };
  const r = await fetch(`/api/projects/${state.ed.project}/annotation?rel=${encodeURIComponent(state.ed.rel)}`, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
  const j = await r.json();
  $('#ed-info').textContent = j.ok ? '已保存 ✓（已审阅）' : ('保存失败: ' + j.error);
  setTimeout(() => $('#ed-info').textContent = `${state.ed.rel} · ${state.ed.shapes.length} 个标注`, 1500);
}
