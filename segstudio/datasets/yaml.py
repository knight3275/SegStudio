"""data.yaml 读取与类别解析，供数据整理和训练分析共用。

布局/路径解析不在这里，仍由各入口保留现有语义。
"""
from __future__ import annotations

import math
from pathlib import Path


def load_yaml(path: Path) -> dict:
    from ultralytics.utils import YAML
    try:
        data = YAML(path.read_text(encoding="utf-8-sig")).parse()
    except (OSError, ValueError, IndexError, TypeError, OverflowError) as exc:
        raise ValueError(f"data.yaml 解析失败: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError("data.yaml 必须是对象")
    return data


def _nc_value(data: dict, *, strict: bool) -> int | None:
    """解析 nc；非严格模式遇到非法/非有限值返回 None。"""
    nc = data.get("nc")
    if strict:
        if not isinstance(nc, int) or isinstance(nc, bool) or not 0 < nc <= 10000:
            raise ValueError("data.yaml 缺少有效 names / nc")
        return nc
    if isinstance(nc, bool):
        return None
    if isinstance(nc, int):
        value = nc
    elif isinstance(nc, float):
        if not math.isfinite(nc) or nc != int(nc):
            return None
        value = int(nc)
    else:
        try:
            value = int(str(nc).strip())
        except (TypeError, ValueError, OverflowError):
            return None
    return value if 0 < value <= 10000 else None


def parse_names(data: dict, *, strict: bool) -> list[str]:
    """解析 names。

    strict=True 用于训练分析：要求 0..n-1 连续编号、nc 一致、名称非空。
    strict=False 用于导入/转换：保留 class id 与名称的对应关系；缺失编号用
    classN 占位，无法安全解释的映射返回空列表，绝不压缩编号。
    """
    names = data.get("names")
    if isinstance(names, dict):
        keys = list(names)
        if not keys:
            if strict:
                raise ValueError("names 必须包含非空类别名")
            return []
        try:
            key_ids = [int(str(k)) for k in keys]
        except (TypeError, ValueError):
            if strict:
                raise ValueError("names 类别 ID 必须从 0 连续编号") from None
            return []
        if strict:
            if sorted(key_ids) != list(range(len(keys))) or \
                    any(str(int(str(k))) != str(k) for k in keys):
                raise ValueError("names 类别 ID 必须从 0 连续编号")
            ordered = sorted(names.items(), key=lambda item: int(str(item[0])))
            if any(not isinstance(v, str) or not v.strip() for _, v in ordered):
                raise ValueError("names 必须包含非空类别名")
            values = [v for _, v in ordered]
            if data.get("nc", len(values)) != len(values):
                raise ValueError("nc 与 names 数量不一致")
            return values
        # 非严格模式：保留编号位置，缺失项占位
        if any(i < 0 for i in key_ids) or max(key_ids, default=-1) > 10000:
            return []
        out = [f"class{i}" for i in range(max(key_ids) + 1)]
        for k, v in names.items():
            i = int(str(k))
            text = str(v).strip() if isinstance(v, (str, int, float)) and not isinstance(v, bool) else ""
            out[i] = text or f"class{i}"
        return out

    if names is None:
        nc = _nc_value(data, strict=strict)
        if nc is None:
            return []
        return [f"class_{i}" for i in range(nc)]

    if not isinstance(names, list):
        if strict:
            raise ValueError("names 必须包含非空类别名")
        return []

    if strict:
        if not names or any(not isinstance(n, str) or not n.strip() for n in names):
            raise ValueError("names 必须包含非空类别名")
        if data.get("nc", len(names)) != len(names):
            raise ValueError("nc 与 names 数量不一致")
        return list(names)

    out = []
    for i, n in enumerate(names):
        text = str(n).strip() if isinstance(n, (str, int, float)) and not isinstance(n, bool) else ""
        out.append(text or f"class{i}")
    return out


def read_names(path: Path, *, strict: bool = False) -> list[str]:
    """读取 data.yaml 的类别名；非严格模式解析失败返回空列表。"""
    try:
        data = load_yaml(path)
        return parse_names(data, strict=strict)
    except (ValueError, TypeError, OverflowError):
        if strict:
            raise
        return []
