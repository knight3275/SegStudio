"""跨模块共享的常量与小工具。"""
import os
from pathlib import Path

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def img_stem(rel: str) -> str:
    return os.path.splitext(rel)[0]


def safe_rel(base: Path | None, rel: str) -> Path | None:
    """把 rel 拼到 base 下并确保不越界；非法时返回 None。"""
    if base is None or not rel:
        return None
    try:
        base_r = base.resolve()
        p = (base_r / rel).resolve()
        p.relative_to(base_r)
        return p
    except (OSError, ValueError):
        return None
