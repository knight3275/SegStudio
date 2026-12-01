# 09 · API 接口

前端全部通过这些 HTTP 接口与后端通信，可 curl 调试、也可被脚本二次调用。

## 项目与图片

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/projects` | 项目列表（含类别、格式、任务、图片数、data.yaml） |
| POST | `/api/projects` | 新建项目（body 含 `id`、`name`、`image_dir` 等，写回 projects.json） |
| GET | `/api/projects/<id>/config` | 项目配置（原始路径、解析后路径、图片/标注统计） |
| POST | `/api/projects/<id>/config` | 更新项目配置（`name/task/format/classes/image_dir/label_dir/data_yaml/weights_roots`） |
| DELETE | `/api/projects/<id>` | 删除项目配置（不删除数据集文件） |
| GET | `/api/projects/<id>/labels?state=&class=&q=&split=&sort=&offset=&limit=&all=&refresh=` | 标签总览（state 支持 all/labeled/unlabeled/pending；汇总含待审阅数；`all=1` 返回全部 rels；`refresh=1` 重建缓存） |
| POST | `/api/projects/<id>/delete` | 批量删除（body: `{rels, target: images/labels/both}`） |
| POST | `/api/projects/<id>/review` | 批量标记已审阅（body: `{rels}`，清除待审阅状态） |
| POST | `/api/projects/<id>/import` | 追加数据（`source_dir/source/split/on_conflict/add_classes`） |
| POST | `/api/projects/<id>/export_dataset` | 一键导出 YOLO 训练集（`output_dir/val_ratio/seed/task/include_unlabeled`，后台任务） |
| POST | `/api/projects/<id>/auto_annotate` | 启动 AI 预标注（`model/scope/conf/iou/imgsz/device`） |
| GET | `/api/auto_annotate/status` | `{running, progress, logs, result, error, stopped}` |
| POST | `/api/auto_annotate/stop` | 停止 AI 预标注 |
| GET | `/api/fs/list?path=&ext=.yaml,.yml` | 目录浏览（`path` 为空时列出盘符；带 `ext` 时同时返回匹配扩展名的文件） |
| POST | `/api/fs/mkdir` | 新建文件夹（body: `{path: 父目录, name: 文件夹名}`，名称不能含路径分隔符） |
| GET | `/api/dataset/inspect?path=` | 识别目录格式（labelme/yolo/coco/voc）、推断任务类型（detect/segment/obb）、建议标注目录与 data.yaml，并读取类别 |
| GET | `/api/projects/<id>/images?split=&pending=&offset=&limit=&all=&refresh=` | 分页图片列表（split: all/train/val；`pending=1` 仅待审阅；`all=1` 返回全部 rels；`refresh=1` 重建缓存） |
| GET | `/api/projects/<id>/image?rel=` | 原图 |
| GET | `/api/projects/<id>/thumb?rel=` | 缩略图（叠加标注，256px） |
| GET | `/api/projects/<id>/preview?rel=` | 大图预览（叠加标注，900px） |
| GET | `/api/projects/<id>/annotation?rel=` | 读标注（统一 shape JSON，含 `pending_review`） |
| POST | `/api/projects/<id>/annotation?rel=` | 保存标注（body: `{shapes, width, height}`）；无效图形返回 400 且不覆盖原文件；成功后清除待审阅 |

`rel` 是图片相对 id（LabelMe 为文件名；YOLO 为 `train/xxx.jpg` 形式），需 URL 编码。

## 模型

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/models` | 扫描各项目 `weights_roots` + 程序目录 `weights/` 得到的 `.pt` 列表（公共权重 `project=null`；含推断任务、mtime） |

## 训练

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/train/start` | 启动训练（body: `{model, no_cudnn, train:{...}, early_stop:{enabled,precision,recall,min_epochs}}`） |
| POST | `/api/train/stop` | 停止训练 |
| GET | `/api/train/status` | `{running, returncode, pid, logs:[...]}` |

## 数据整理

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/dataset/scan` | 扫描输入目录（body: `{source, task, input_dir, label_dir, classes}`），返回总数/有标注/无标注与示例 |
| POST | `/api/dataset/convert` | 启动整理（body: `{source, target, task, input_dir, label_dir, output_dir, classes, val_ratio, seed, layout, include_unlabeled}`；`layout=flat` 时输出目录即 YOLO 数据集根） |
| GET | `/api/dataset/status` | `{running, progress:{done,total}, logs:[...], result, error, stopped}` |
| POST | `/api/dataset/stop` | 停止整理 |

## 实时测试

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/live/sources` | 可用源（realsense/webcam）与默认参数 |
| GET | `/api/live/stream?model=&source=&conf=&imgsz=&device=&width=&height=&fps=` | MJPEG 实时流 |
| GET | `/api/live/status` | `{running, stats:{fps,latency_ms,n,conf,error}}` |
| POST | `/api/live/stop` | 停止实时推理 |

## 示例

```bash
# 项目列表
curl http://localhost:8001/api/projects

# 读某图标注
curl 'http://localhost:8001/api/projects/ibvs_fabric/annotation?rel=cloth1_xxx.png'

# 保存标注
curl -X POST 'http://localhost:8001/api/projects/ibvs_fabric/annotation?rel=cloth1_xxx.png' \
  -H 'Content-Type: application/json' \
  -d '{"width":1280,"height":720,"shapes":[{"type":"polygon","label":"fabric","points":[[0,0],[100,0],[100,100]]}]}'

# 扫描目录（转换前预览）
curl -X POST http://localhost:8001/api/dataset/scan \
  -H 'Content-Type: application/json' \
  -d '{"source":"auto","task":"segment","input_dir":"D:/datasets/raw"}'
```

> 静态页面与项目图片/标注接口都做了路径边界校验；`/static/../...` 和越界的 `rel` 会返回 404/400。
