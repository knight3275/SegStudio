# SegStudio

本地运行的标注、数据整理、训练与推理 Web 工具，支持目标检测、实例分割和旋转框。

**日常流程：新建项目 → 人工标注 / AI 预标注 → 复核 → 导出 YOLO → 训练 → 图片、视频或相机测试。**

## 安装与启动

先安装 uv，再在项目目录执行；Python 3.12 与依赖由 uv 管理。

| 平台 | 安装（CPU / CUDA 二选一） | 启动 |
|---|---|---|
| Windows | `install.bat cpu` 或 `install.bat cuda` | `run.bat` |
| Linux | `bash install.sh cpu` 或 `bash install.sh cuda` | `bash run.sh` |

需要 RealSense 时在安装命令后追加 `realsense`。浏览器地址以终端输出为准；启动脚本使用已有 `.venv`，更新依赖或切换 CPU / CUDA 时重跑安装脚本。

## 使用文档

| 场景 | 文档 |
|---|---|
| 首次运行、迁移机器、连接服务 | [快速开始与部署](docs/01-快速开始与部署.md) |
| 图片、标签、类别与模型路径 | [项目配置](docs/02-项目配置.md) |
| 浏览、筛选、绘图与保存 | [查看与编辑标注](docs/03-查看与编辑标注.md) |
| 从示例学习、模型预标注与复核 | [AI 标注](docs/04-AI预标注.md) |
| 追加、转换、删除、导出与格式规则 | [数据整理与维护](docs/05-数据整理与维护.md) |
| 参数建议、训练、续训与实时推理 | [训练与测试](docs/06-训练与实时测试.md) |
| 程序调用 | [API 接口](docs/07-API接口.md) |
| 发布前人工回归 | [浏览器冒烟清单](docs/08-浏览器冒烟清单.md) |

## 开发与验证

```powershell
# Windows；Linux 将解释器替换为 .venv/bin/python
.venv\Scripts\python.exe scripts/check.py
.venv\Scripts\python.exe scripts/check.py --no-js
```

统一检查运行 pytest、ruff 和前端模块回归；前端需要 Node 20+，缺少 Node 时用 `--no-js` 跳过。性能基准：`scripts/bench_cache.py --n 500 --pages 30`（使用临时数据）；发布前另按浏览器清单验证布局与交互。

| 路径 | 职责 |
|---|---|
| `app.py`、`segstudio/app.py` | 启动入口、HTTP 路由 |
| `segstudio/projects/` | 项目仓库、查询、写入、导入与审阅 |
| `segstudio/annotations/`、`segstudio/datasets/` | 标注解析编码、数据集转换 |
| `segstudio/jobs.py`、`segstudio/training/`、`segstudio/live.py` | 后台任务、训练调参、实时推理 |
| `static/` | 页面、样式与前端 ES modules |
| `tests/`、`scripts/` | 回归测试、检查与基准工具 |
| `projects.json`、`pyproject.toml`、`uv.lock` | 项目配置、依赖声明与版本锁定 |

公共模型放在 `weights/`；数据集和训练结果可独立存放。文档按使用主题维护，修复过程与调试记录留在版本历史中。
