"""共享标注解码规则：类别映射、YOLO 行解析、LabelMe shape 解析。

只做纯解析，不读写文件；调用方自行决定把 ValueError 变成异常还是警告。
"""
from __future__ import annotations

import math

from segstudio.contracts import Task
DEFAULT_LABEL = "object"


def label_of(classes: list[str], cls: int) -> str:
    """YOLO class id → 类别名；越界时回退到 classN。"""
    return classes[cls] if 0 <= cls < len(classes) else f"class{cls}"


def yolo_values_ok(vals: list[float]) -> bool:
    """bbox 为 4 个值；polygon/obb 为 ≥6 且偶数个值。"""
    return len(vals) == 4 or (len(vals) >= 6 and len(vals) % 2 == 0)


def parse_yolo_line(line: str) -> tuple[int, list[float]]:
    """解析一行 YOLO 标签，返回 (class_id, 数值列表)。

    类别必须是有限的非负整数；0.9、-1、inf、1e309 都按坏行处理（ValueError）。
    """
    parts = line.split()
    if len(parts) < 5:
        raise ValueError("字段不足（至少 class + 4 个坐标）")
    try:
        cls_num = float(parts[0])
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"类别 ID 无法解析: {parts[0]}") from None
    if not math.isfinite(cls_num) or cls_num < 0 or cls_num != int(cls_num):
        raise ValueError(f"类别 ID 必须是非负整数: {parts[0]}")
    try:
        vals = [float(v) for v in parts[1:]]
    except (TypeError, ValueError, OverflowError) as e:
        raise ValueError(f"无法解析坐标: {e}") from None
    if not all(math.isfinite(v) for v in vals):
        raise ValueError("坐标含非有限数值")
    if not yolo_values_ok(vals):
        raise ValueError("点数不完整（应为 4 或 ≥6 且为偶数）")
    return int(cls_num), vals


def yolo_to_shape(cls: int, vals: list[float], task: Task,
                  classes: list[str], w: int, h: int) -> dict:
    """把一行 YOLO 数值转成统一 shape（像素坐标）。"""
    if w <= 0 or h <= 0:
        raise ValueError("图片宽高无效")
    if not yolo_values_ok(vals):
        raise ValueError("点数不完整（应为 4 或 ≥6 且为偶数）")
    label = label_of(classes, cls)
    if len(vals) == 4:
        cx, cy, bw, bh = vals
        return {"type": "rect", "label": label,
                "points": [[(cx - bw / 2) * w, (cy - bh / 2) * h],
                           [(cx + bw / 2) * w, (cy + bh / 2) * h]]}
    pts = [[vals[i] * w, vals[i + 1] * h]
           for i in range(0, len(vals), 2)]
    typ = "obb" if task == "obb" and len(pts) == 4 else "polygon"
    return {"type": typ, "label": label, "points": pts}


def labelme_to_shape(shape: dict, classes: list[str]) -> dict:
    """LabelMe shape → 统一 shape；结构错误统一抛 ValueError。"""
    if not isinstance(shape, dict):
        raise ValueError("shape 必须是对象")
    pts = shape.get("points")
    if not isinstance(pts, (list, tuple)):
        raise ValueError("points 必须是数组")
    if len(pts) < 2:
        raise ValueError("点数不足")
    points = []
    for i, p in enumerate(pts):
        if not isinstance(p, (list, tuple)) or len(p) < 2:
            raise ValueError(f"第 {i + 1} 个点格式无效")
        try:
            x, y = float(p[0]), float(p[1])
        except (TypeError, ValueError, OverflowError) as e:
            raise ValueError(f"第 {i + 1} 个点坐标无效: {e}") from None
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError(f"第 {i + 1} 个点含非有限数值")
        points.append([x, y])
    label = str(shape.get("label") or (classes[0] if classes else DEFAULT_LABEL))
    typ = "rect" if shape.get("shape_type") == "rectangle" else "polygon"
    return {"type": typ, "label": label, "points": points}
