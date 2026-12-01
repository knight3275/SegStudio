"""跨模块共享的常量与小工具。"""
import os

IMG_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def img_stem(rel: str) -> str:
    return os.path.splitext(rel)[0]
