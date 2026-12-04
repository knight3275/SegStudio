import { $ } from './utils.js';

export function showModal(sel, on) { $(sel).style.display = on ? 'flex' : 'none'; }

// 后端回传滚动窗口 + 首行绝对序号。前端按“行序号 + 行内偏移”保留阅读锚点。
// 行位置统一用 getBoundingClientRect 换算成日志框内容坐标，避免 offsetTop
// 受 offsetParent 影响（日志框本身没有 position）。
export function renderRollingLog(box, lines, logStart = 0) {
  const atBottom = box.scrollTop + box.clientHeight >= box.scrollHeight - 20;
  const oldStart = Number(box.dataset.logStart);
  let anchorSeq = null;
  let anchorOffset = 0;

  if (!atBottom && box.children.length && Number.isFinite(oldStart)) {
    const boxTop = box.getBoundingClientRect().top;
    const children = box.children;
    for (let i = 0; i < children.length; i++) {
      const rect = children[i].getBoundingClientRect();
      const top = rect.top - boxTop + box.scrollTop;
      if (top + rect.height > box.scrollTop) {
        anchorSeq = oldStart + i;
        anchorOffset = Math.max(0, box.scrollTop - top);
        break;
      }
    }
  }

  // 每行一个 block，便于按行测量位置，也能正确处理长行换行
  const frag = document.createDocumentFragment();
  for (const line of lines) {
    const el = document.createElement('div');
    el.textContent = line;
    frag.appendChild(el);
  }
  box.replaceChildren(frag);
  box.dataset.logStart = String(logStart);

  if (atBottom) {
    box.scrollTop = box.scrollHeight;
    return;
  }
  if (anchorSeq == null) return;
  const index = anchorSeq - logStart;
  if (index < 0 || index >= box.children.length) {
    // 锚点已被滚动窗口淘汰：定位到最早保留行
    box.scrollTop = 0;
    return;
  }
  const target = box.children[index];
  const rect = target.getBoundingClientRect();
  const top = rect.top - box.getBoundingClientRect().top + box.scrollTop;
  box.scrollTop = Math.min(
    Math.max(0, box.scrollHeight - box.clientHeight),
    top + anchorOffset,
  );
}
