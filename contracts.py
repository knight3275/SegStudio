"""核心数据结构契约（TypedDict）。

注意：TypedDict 只提供静态约束；落盘前的运行时校验在 annotation_io.validate_shape。
"""
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

Task = Literal["segment", "detect", "obb"]
Format = Literal["labelme", "yolo"]
ShapeType = Literal["polygon", "rect", "obb"]


class Shape(TypedDict):
    """统一图形模型，坐标为原图像素。"""
    type: ShapeType
    label: str
    points: list[list[float]]


class RawProject(TypedDict):
    """projects.json 中的原始项目条目（路径保留字符串写法）。"""
    id: str
    name: NotRequired[str]
    task: NotRequired[Task]
    format: NotRequired[Format]
    classes: NotRequired[list[str]]
    image_dir: NotRequired[str | None]
    label_dir: NotRequired[str | None]
    data_yaml: NotRequired[str | None]
    weights_roots: NotRequired[list[str]]


class ResolvedProject(TypedDict):
    """运行期项目对象：路径已解析为 Path，并保留原始条目。"""
    id: str
    name: str
    task: Task
    format: Format
    classes: list[str]
    image_dir: Path | None
    label_dir: Path | None
    data_yaml: Path | None
    weights_roots: list[Path | None]
    _raw: RawProject


class ImageEntry(TypedDict):
    rel: str
    split: NotRequired[str | None]
    name: str
    has_label: bool


class Sample(TypedDict):
    """各格式加载器输出的统一样本。"""
    image: Path
    rel: str
    width: int
    height: int
    shapes: list[Shape]
    has_labels: bool
    split: str | None


class LoadResult(TypedDict):
    """各格式加载器的统一返回：样本、类别、警告。"""
    samples: list[Sample]
    classes: list[str]
    warnings: list[str]


class Annotation(TypedDict):
    format: Format
    task: Task
    classes: list[str]
    width: int
    height: int
    shapes: list[Shape]
    meta: dict
    pending_review: NotRequired[bool]
