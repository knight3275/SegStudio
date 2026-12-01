# SegStudio · 分割/检测 标注-训练-实时测试 一体化工具

一个自包含、方便转发部署的 Web 工具，把 **标注查看 / 标注编辑 / 模型训练 / 实时测试** 集成到同一个界面里，兼容多种标注格式与任务类型。

- **零 Web 依赖**：后端只用 Python 标准库，前端是单页 HTML/JS，浏览器打开即用。
- **兼容性强**：同一套代码同时处理 **LabelMe JSON**（X-AnyLabeling 导出）与 **YOLO txt**（seg / detect / obb）标注；实例分割、目标检测、旋转框三类任务都能查看、编辑、训练、实时测试。
- **部署方便**：整个目录拷走即用，换机器只需改一个 `projects.json`（数据集/模型路径）。

## 功能一览

| 模块 | 说明 | 文档 |
|---|---|---|
| 标注查看 | 分页浏览图片，叠加 mask/polygon/框，一键进编辑器 | [04-标注查看](docs/04-标注查看.md) |
| 标注编辑 | 网页画布画/改/删 polygon 与矩形框，存回原生格式 | [05-标注编辑](docs/05-标注编辑.md) |
| 项目配置 | 网页内填写/浏览数据集路径，自动统计图片与标注，无需重启 | [03-项目配置](docs/03-项目配置.md) |
| 数据整理 | LabelMe / YOLO / COCO / VOC 互转，自动划分 train/val | [11-数据整理](docs/11-数据整理.md) |
| 数据维护 | 追加新数据、标签总览、批量删除、一键导出可训练 YOLO 数据集 | [12-数据维护](docs/12-数据维护.md) |
| AI 预标注 | 用本地权重批量预标注，人工复核修改 | [13-AI标注](docs/13-AI标注.md) |
| 训练 | 后台拉起 Ultralytics 训练，实时刷日志、可停止 | [06-训练](docs/06-训练.md) |
| 实时测试 | RealSense / 摄像头实时推理，MJPEG 推流 + 统计 | [07-实时测试](docs/07-实时测试.md) |

## 快速开始

### 1. 安装依赖（首次）

```bash
# 有 NVIDIA GPU（cu128）：
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
# 纯 CPU 机器：
pip install -r requirements-cpu.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 启动

**Windows（推荐双击）：**

- 双击 **`run.bat`**：自动使用 `segstudio` 环境启动服务并打开浏览器
- 也可在终端带参数运行，例如 `run.bat --port 8002`

**Linux / macOS：**

```bash
conda activate segstudio
./run.sh                 # 自动打开浏览器
# 或手动启动：python3 app.py
```

首次运行若提示没有执行权限：`chmod +x run.sh`。

**手动启动（跨平台）：**

```bash
python app.py [--host 0.0.0.0] [--port 8001] [--open]
```

终端会打印本机 / 局域网可访问地址，默认 `http://127.0.0.1:8001`。
`run.bat` / `run.sh` 默认带 `--open`；不想自动开浏览器时直接用 `python app.py`。

### 3. 配置数据集路径

在网页「标注」页点 **⚙ 项目设置** 填写图片/标注目录；也可直接编辑 `projects.json`（改完需重启服务）。

## 目录结构

```
seg_studio/
├── app.py             # 后端入口（HTTP 路由、预览、实时推流）
├── app_config.py      # 配置 facade（组合项目仓库与待审阅存储）
├── project_store.py   # projects.json 持久化与项目对象解析
├── review_store.py    # AI 预标注的待审阅状态（用户缓存）
├── annotation_io.py   # 标注读写与格式转换（LabelMe JSON / YOLO txt 统一实现）
├── common.py          # 共享常量与工具（图片扩展名、文件名 stem）
├── contracts.py       # TypedDict 数据契约（项目/shape/sample/annotation）
├── cache_store.py     # 应用级缓存（列表/标签索引/缩略图，版本号失效）
├── project_data.py    # 图片列表、路径解析、项目统计、标注读写包装
├── jobs.py            # 后台任务（训练 / 数据整理 / AI 预标注）
├── train_worker.py    # 训练子进程（读 JSON 配置跑 Ultralytics）
├── dataset_tools.py   # 数据整理：LabelMe/YOLO/COCO/VOC 互转 + 自动划分
├── projects.json      # ★ 项目/数据集/模型路径配置（网页内可改，也可手改）
├── run.sh / run.bat   # 一键启动脚本（Linux/macOS / Windows）
├── requirements.txt   # Python 依赖（GPU / cu128）
├── requirements-cpu.txt  # 纯 CPU 依赖（torch CPU 轮子）
├── requirements-dev.txt  # 开发依赖（pytest / ruff）
├── pyproject.toml     # pytest / ruff 配置
├── tests/             # 单元与 API 测试
├── static/
│   ├── index.html     # 页面结构
│   ├── app.css        # 前端样式
│   └── js/            # 前端 ES modules
│       ├── main.js      # 入口：导航、启动
│       ├── utils.js     # DOM/查询/转义工具
│       ├── state.js     # 全局状态与 proj()
│       ├── projects.js  # 项目列表加载
│       ├── models.js    # 模型发现与训练模型下拉
│       ├── init.js      # 初始化
│       ├── annotate.js  # 标注列表、标签总览、批量管理、编辑器
│       ├── train.js     # 训练面板
│       ├── live.js      # 实时测试面板
│       └── data.js      # AI 标注、数据整理、导入导出、项目设置
├── weights/           # 可选：公共本地权重目录（自动扫描，所有项目可用）
└── docs/              # 每个功能的详细说明
```

## 部署流程

1. 把整个 `seg_studio/` 目录拷过去（zip / scp 均可）。
2. 安装依赖：有 GPU 用 `requirements.txt`（cu128），纯 CPU 用 `requirements-cpu.txt`。
3. 启动后在网页「项目设置」里配置数据集路径；也可直接编辑 `projects.json`（支持 `~` 和相对本包的路径）。
4. 启动：Windows 双击 `run.bat`；Linux/macOS 先 `conda activate segstudio` 再 `./run.sh`。
   手动方式：`python app.py --host 0.0.0.0 --port 8001`。
5. 局域网其它机器浏览器访问 `http://<该机IP>:8001`。

详见 [02-部署指南](docs/02-部署指南.md)。

## 开发与测试

```bash
pip install -r requirements-dev.txt
pytest            # 单元 + API 测试
ruff check .      # 静态检查
```

测试覆盖：标注格式转换与保存校验、四种源格式加载、命名冲突、配置 revision 与缓存重试、待审阅状态持久化、API 路径越界与保存失败保护。

## 文档索引

- [01-快速开始](docs/01-快速开始.md)
- [02-部署指南](docs/02-部署指南.md)
- [03-项目配置](docs/03-项目配置.md)
- [04-标注查看](docs/04-标注查看.md)
- [05-标注编辑](docs/05-标注编辑.md)
- [06-训练](docs/06-训练.md)
- [07-实时测试](docs/07-实时测试.md)
- [08-标注格式兼容性](docs/08-标注格式兼容性.md)
- [09-API接口](docs/09-API接口.md)
- [10-常见问题](docs/10-常见问题.md)
- [11-数据整理](docs/11-数据整理.md)
- [12-数据维护](docs/12-数据维护.md)
- [13-AI标注](docs/13-AI标注.md)
