import { $, qs } from './utils.js';
import { state, proj } from './state.js';
import { refreshCurrent } from './annotate.js';
import { cleanDraft, displayPoints, pointInShape, polygonArea } from './geometry.js';

// ---------- 标注：编辑器 ----------
let editorPending = false;

function renderEditorInfo() {
  if (!state.ed.rel) return;
  const dims = state.ed.width && state.ed.height
    ? ` · ${state.ed.width}×${state.ed.height}` : '';
  const text = `${editorPending ? '【待审阅】' : ''}` +
    `${state.ed.rel}${dims} · ${state.ed.shapes.length} 个标注`;
  const el = $('#ed-info');
  el.textContent = text;
  el.title = text;
}

function setSaveState(text, kind = '', title = '') {
  const el = $('#ed-save-state');
  el.textContent = text;
  el.title = title;
  el.className = `editor-save-state${kind ? ' ' + kind : ''}`;
}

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
  editVersion = 0; savedVersion = 0; dirty = false; saveFailed = false;
  editorPending = false; setSaveState('');
  $('#ed-info').textContent = rel; $('#ed-info').title = rel;
  setMode(defaultTool(p.task));            // 检测默认矩形，分割/旋转框默认多边形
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
    editorPending = !!ann.pending_review;
    renderEditorInfo();
    redraw();
  };
  img.src = `/api/projects/${id}/image?rel=${encodeURIComponent(rel)}`;
}
$('#ed-back').onclick = async () => {
  if (!(await flushSave())) {
    setSaveState('保存失败，未离开当前图片', 'err');
    return;
  }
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
  if (!(await flushSave())) {
    setSaveState('保存失败，未切换图片', 'err');
    return;
  }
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
  state.ed.hoverVertex = null; state.ed.hoverClose = false;
  state.ed.mergeTarget = null; state.ed.draft = [];
  document.querySelectorAll('[data-tool]').forEach(b => b.classList.toggle('on', b.dataset.tool === m));
  $('#ed-canvas').style.cursor = m === 'select' ? 'default' : 'crosshair';
}
// 打开图片时按项目任务选择默认工具：检测→矩形，分割/旋转框→多边形
function defaultTool(task) {
  if (task === 'segment' || task === 'obb') return 'polygon';
  if (task === 'detect') return 'rect';
  return 'select';
}
document.querySelectorAll('[data-tool]').forEach(b => b.onclick = () => setMode(b.dataset.tool));
$('#ed-undo').onclick = undo;
$('#ed-save').onclick = saveEditor;

// ---------- 自动保存 ----------
const AUTOSAVE_KEY = 'segstudio.editor.autosave';
let editVersion = 0;                  // 当前编辑会话的修改版本
let savedVersion = 0;                 // 已成功写回的版本
let dirty = false;                    // 仍有未写回修改
let saveFailed = false;               // 当前图片最近一次保存是否失败
let saveChain = Promise.resolve(true); // 串行保存，结果为是否成功

function markDirty() { editVersion += 1; dirty = true; }

// 每次编辑完成后调用：记录脏状态；自动保存开启时立即写回
function afterEdit() {
  markDirty();
  renderEditorInfo();
  const box = $('#ed-autosave');
  if (box && box.checked) saveEditor();
  else setSaveState('未保存', 'warn');
}

function initAutoSave() {
  const box = $('#ed-autosave');
  if (!box) return;
  try { box.checked = localStorage.getItem(AUTOSAVE_KEY) === '1'; } catch (e) { /* 隐私模式忽略 */ }
  box.onchange = () => {
    try { localStorage.setItem(AUTOSAVE_KEY, box.checked ? '1' : '0'); } catch (e) { /* ignore */ }
    if (box.checked && dirty) saveEditor();
  };
}
initAutoSave();

// 离开当前图片前：自动保存模式下提交未保存修改，并等待在途保存完成。
// 返回 false 表示当前图片仍有未成功写回的修改，调用方必须留在当前图片。
async function flushSave() {
  const box = $('#ed-autosave');
  if (dirty && box && box.checked) {
    const ok = await saveEditor();
    if (!ok) return false;
  }
  await saveChain;
  return !(dirty && saveFailed);
}

function undo() {
  if (state.ed.undo.length) {
    state.ed.shapes = state.ed.undo.pop(); state.ed.selected = null; redraw();
    afterEdit();
  }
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
    if (Array.isArray(d[0])) {
      // 草稿顶点：满 3 个点后起点变成绿色大圆点，提示“点这里闭合”
      const k = canvasUiScale();
      const closeable = d.length >= 3;
      d.forEach((p, i) => {
        const isStart = i === 0;
        const hot = isStart && closeable && state.ed.hoverClose;
        const px = p[0] * s, py = p[1] * s;
        if (isStart && closeable) {
          ctx.beginPath();
          ctx.arc(px, py, (hot ? 11 : 9) * k, 0, Math.PI * 2);
          ctx.strokeStyle = hot ? '#fff' : 'rgba(62,207,142,0.75)';
          ctx.lineWidth = 1.5 * k;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(px, py, (hot ? 8 : (isStart && closeable ? 6 : 3.5)) * k, 0, Math.PI * 2);
        ctx.fillStyle = isStart && closeable ? '#3ecf8e' : '#fff';
        ctx.fill();
        ctx.lineWidth = (hot ? 3 : (isStart && closeable ? 2 : 1)) * k;
        ctx.strokeStyle = isStart && closeable ? (hot ? '#fff' : '#0b3d2a') : '#000';
        ctx.stroke();
      });
    }
  }
}

// 画布内部像素 / 屏幕像素，用于让草稿点的大小在不同缩放下都清晰
function canvasUiScale() {
  const c = $('#ed-canvas');
  const rw = c.getBoundingClientRect().width || c.width || 1;
  return c.width / rw || 1;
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
    const merge = state.ed.mergeTarget &&
      state.ed.mergeTarget.shape === shIndex && state.ed.mergeTarget.vertex === vi;
    const r = active ? 6 : (selected ? 4.5 : 3.5);
    if (hovered || merge) {
      ctx.beginPath();
      ctx.arc(p[0], p[1], r + (merge ? 6 : 4), 0, Math.PI * 2);
      ctx.strokeStyle = '#3ecf8e';
      ctx.lineWidth = 2.5;
      ctx.stroke();
      ctx.lineWidth = selected ? 3 : 2;
    }
    ctx.fillStyle = active ? '#ffd166' : (merge ? '#3ecf8e' : (hovered ? '#3ecf8e' : '#fff'));
    ctx.beginPath();
    ctx.arc(p[0], p[1], (hovered || merge) ? Math.max(r, 6) : r, 0, 7);
    ctx.fill();
  });
  ctx.fillStyle = rgb(color);
  ctx.fillText(sh.label, pts[0][0], Math.max(12, pts[0][1] - 6));
}

function mousePos(e) {
  const c = $('#ed-canvas'), r = c.getBoundingClientRect();
  return [(e.clientX - r.left) / r.width * state.ed.width, (e.clientY - r.top) / r.height * state.ed.height];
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
// 闭合命中半径：按屏幕像素换算（约 14px），图片缩小时也能点中起点
function draftCloseRadius() {
  const c = $('#ed-canvas');
  const rw = c.getBoundingClientRect().width || 1;
  return Math.max(6, 14 * state.ed.width / rw);
}
// 顶点合并半径：把顶点拖到同多边形的另一个顶点约 10px 内松手即合并
function mergeRadius() {
  const c = $('#ed-canvas');
  const rw = c.getBoundingClientRect().width || 1;
  return Math.max(5, 10 * state.ed.width / rw);
}
function updateMergeTarget(drag) {
  state.ed.mergeTarget = null;
  const sh = state.ed.shapes[drag.shape];
  if (!sh || sh.type !== 'polygon' || sh.points.length <= 3) return;
  const pts = displayPoints(sh);
  const rad = mergeRadius();
  const cur = pts[drag.vertex];
  if (!cur) return;
  for (let j = 0; j < pts.length; j++) {
    if (j === drag.vertex) continue;
    if (Math.hypot(cur[0] - pts[j][0], cur[1] - pts[j][1]) <= rad) {
      state.ed.mergeTarget = { shape: drag.shape, vertex: j };
      sh.points[drag.vertex] = [pts[j][0], pts[j][1]];  // 吸附到目标点
      return;
    }
  }
}
function mergeDraggedVertex(drag) {
  const sh = state.ed.shapes[drag.shape];
  if (!sh || sh.type !== 'polygon' || !state.ed.mergeTarget || sh.points.length <= 3) {
    afterEdit();
    return;
  }
  sh.points.splice(drag.vertex, 1);   // 去掉被拖的点，保留目标点
  state.ed.selected = drag.shape;
  state.ed.activeVertex = null;
  state.ed.hoverVertex = null;
  state.ed.mergeTarget = null;
  redraw();
  afterEdit();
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
  state.ed.mergeTarget = null;   // 每次按下重新判断是否可合并
  if (mode === 'polygon') {
    const d = state.ed.draft;
    // 点到起点附近：够 3 点就闭合；不够就忽略，避免加一个和起点重合的点
    if (Array.isArray(d[0]) &&
        Math.hypot(x - d[0][0], y - d[0][1]) <= draftCloseRadius()) {
      if (d.length >= 3) closePolygon();
      return;
    }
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
    if (h != null) { pushUndo(); state.ed.shapes.splice(h, 1); redraw(); afterEdit(); }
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
      drag.moved = true;
      updateMergeTarget(drag);
      redraw();
    } else if (drag.shape != null) {
      const sh = state.ed.shapes[drag.shape];
      const [dx, dy] = [x - drag.off[0], y - drag.off[1]];
      sh.points = sh.points.map(p => [p[0] + dx, p[1] + dy]);
      drag.off = [x, y];
      drag.moved = true;
      redraw();
    }
  } else if (state.ed.mode === 'polygon' && state.ed.draft.length) {
    const d = state.ed.draft;
    const canClose = d.length >= 3 && Array.isArray(d[0]) &&
      Math.hypot(x - d[0][0], y - d[0][1]) <= draftCloseRadius();
    state.ed.hoverClose = canClose;
    canvas.style.cursor = canClose ? 'pointer' : 'crosshair';
    redraw(); // 预览线和草稿顶点在 redraw 里已画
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
  let changed = false;
  if (state.ed.hoverVertex) { state.ed.hoverVertex = null; changed = true; }
  if (state.ed.hoverClose) { state.ed.hoverClose = false; changed = true; }
  if (state.ed.mergeTarget) { state.ed.mergeTarget = null; changed = true; }
  if (state.ed.mode === 'polygon') canvas.style.cursor = 'crosshair';
  if (changed) redraw();
});
canvas.addEventListener('mouseup', () => {
  if (drag && state.ed.mode === 'rect') {
    if (state.ed.draft.length) {
      const s = state.ed.draft[0];
      const dx = Math.abs(s.points[0][0] - s.points[1][0]);
      const dy = Math.abs(s.points[0][1] - s.points[1][1]);
      if (dx > 2 && dy > 2) {
        pushUndo(); state.ed.shapes.push(s); state.ed.draft = [];
        afterEdit();
      }
    }
    state.ed.draft = []; redraw();
  } else if (drag && drag.moved) {
    if (drag.type === 'vertex' && state.ed.mergeTarget) {
      mergeDraggedVertex(drag);   // 拖到另一个顶点上：合并成一个点
    } else {
      afterEdit();                // 普通顶点/整体拖动结束才保存
    }
  }
  drag = null;
  state.ed.activeVertex = null;
  state.ed.mergeTarget = null;
});
canvas.addEventListener('dblclick', () => { if (state.ed.mode === 'polygon') closePolygon(); });

function closePolygon() {
  const pts = cleanDraft(state.ed.draft, Math.max(1, draftCloseRadius() * 0.4));
  let changed = false;
  if (pts.length >= 3 && polygonArea(pts) >= 4) {
    pushUndo();
    state.ed.shapes.push({ type: 'polygon', label: $('#ed-class').value, points: pts });
    changed = true;
  }
  state.ed.draft = [];
  state.ed.hoverClose = false;
  if (state.ed.mode === 'polygon') canvas.style.cursor = 'crosshair';
  redraw();
  if (changed) afterEdit();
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
  // 单键快捷键：A/D 切图，Q/W/E 切工具（避免和 Ctrl/Alt 组合键冲突）
  if (!typing && !e.ctrlKey && !e.metaKey && !e.altKey) {
    const key = e.key.toLowerCase();
    if (key === 'a') { e.preventDefault(); stepImage(-1); return; }
    if (key === 'd') { e.preventDefault(); stepImage(1); return; }
    if (key === 'q') { e.preventDefault(); setMode('polygon'); return; }
    if (key === 'w') { e.preventDefault(); setMode('rect'); return; }
    if (key === 'e') { e.preventDefault(); setMode('select'); return; }
  }
  if (e.key === 'Enter') { if (state.ed.mode === 'polygon') closePolygon(); }
  else if (e.key === 'Escape') {
    state.ed.draft = []; state.ed.hoverClose = false; state.ed.mergeTarget = null;
    drag = null;
    if (state.ed.mode === 'polygon') canvas.style.cursor = 'crosshair';
    redraw();
  }
  else if (e.key === 'Delete' || e.key === 'Backspace') {
    if (state.ed.selected != null) {
      pushUndo(); state.ed.shapes.splice(state.ed.selected, 1); state.ed.selected = null;
      redraw(); afterEdit();
    }
  } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 'z') { e.preventDefault(); undo(); }
  else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === 's') { e.preventDefault(); saveEditor(); }
  else if (!e.ctrlKey && !e.metaKey && !e.altKey && e.key.toLowerCase() === 's') {
    if (typing) return;
    e.preventDefault();
    saveEditor();
  }
});

function saveEditor() {
  if (!state.ed.project || !state.ed.rel) return Promise.resolve(true);
  // 快照当前图片与形状：保存期间切图/继续编辑不会把内容写到别的图上
  const project = state.ed.project, rel = state.ed.rel;
  const version = editVersion;
  const body = { shapes: JSON.parse(JSON.stringify(state.ed.shapes)),
                 width: state.ed.width, height: state.ed.height };
  const isCurrent = () => state.ed.project === project && state.ed.rel === rel;
  const job = saveChain.then(async () => {
    if (isCurrent()) setSaveState('保存中…');
    try {
      const r = await fetch(`/api/projects/${project}/annotation?rel=${encodeURIComponent(rel)}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
      const j = await r.json();
      const ok = r.ok && !!j.ok;
      if (ok) {
        if (isCurrent()) {
          editorPending = false;
          savedVersion = Math.max(savedVersion, version);
          dirty = editVersion > savedVersion;
          saveFailed = false;
          renderEditorInfo();
          setSaveState('已保存 ✓', 'ok');
        }
      } else if (isCurrent()) {
        saveFailed = true;
        renderEditorInfo();
        setSaveState('保存失败', 'err', j.error || `HTTP ${r.status}`);
      }
      return ok;
    } catch (e) {
      if (isCurrent()) {
        saveFailed = true;
        renderEditorInfo();
        setSaveState('保存失败', 'err', e.message);
      }
      return false;
    }
  });
  saveChain = job;
  return job;
}

window.addEventListener('seg:open-editor', e => { openEditor(e.detail.rel); });
