// 编辑器纯几何函数：不依赖 DOM、state 或画布。

// 统一返回显示用的顶点（矩形补成 4 个角）
export function displayPoints(sh) {
  let pts = sh.points.map(p => [p[0], p[1]]);
  if (sh.type === 'rect' && pts.length >= 2) {
    const [x1, y1] = pts[0], [x2, y2] = pts[pts.length - 1];
    pts = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]];
  }
  return pts;
}

export function pointInShape(x, y, sh) {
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

export function polygonArea(pts) {
  if (pts.length < 3) return 0;
  let s = 0;
  for (let i = 0; i < pts.length; i++) {
    const [x1, y1] = pts[i], [x2, y2] = pts[(i + 1) % pts.length];
    s += x1 * y2 - x2 * y1;
  }
  return Math.abs(s) / 2;
}

// 闭合前清理重复点：距离小于 rad 的连续点合并，末尾与起点过近的点移除。
export function cleanDraft(pts, rad) {
  const out = [];
  for (const p of pts) {
    if (!Array.isArray(p)) continue;
    const q = out[out.length - 1];
    if (!q || Math.hypot(p[0] - q[0], p[1] - q[1]) > rad) out.push(p);
  }
  while (out.length > 1 &&
         Math.hypot(out[0][0] - out[out.length - 1][0],
                    out[0][1] - out[out.length - 1][1]) <= rad) {
    out.pop();
  }
  return out;
}
