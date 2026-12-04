# API 接口

基础地址使用服务实际地址，如 `http://127.0.0.1:8001`。请求体为 JSON；文件路径属于服务端，`rel` 为相对项目图片根目录的路径，可含子目录，放入查询参数时需 URL 编码。

## 项目、图片与标注

下表 `<id>` 为项目 ID；创建与更新字段见[项目配置](02-项目配置.md)。

| 方法 | 路径 | 关键参数 / 结果 |
|---|---|---|
| GET / POST | `/api/projects` | 列出项目 / 创建项目 |
| GET / POST | `/api/projects/<id>/config` | 读取 / 更新配置 |
| DELETE | `/api/projects/<id>` | 只删除项目配置 |
| GET | `/api/projects/<id>/images` | `split/pending/offset/limit/all/refresh`；`all=1` 返回全部 `rels` |
| GET | `/api/projects/<id>/labels` | `state/class/q/split/sort/offset/limit/all/refresh`；统计、筛选与分页 |
| GET | `/api/projects/<id>/image?rel=` | 原图 |
| GET | `/api/projects/<id>/thumb?rel=` | 叠加标注缩略图，最大边 256 |
| GET | `/api/projects/<id>/preview?rel=` | 叠加标注预览，最大边 900 |
| GET / POST | `/api/projects/<id>/annotation?rel=` | 读统一 shape / 保存 `{width,height,shapes}`；读取含 `pending_review` |
| POST | `/api/projects/<id>/delete` | `{rels,target}`，target 为 `images/labels/both`，永久删除 |
| POST | `/api/projects/<id>/review` | `{rels}`，批量标记已审阅 |
| POST | `/api/projects/<id>/review_migrate` | 旧版记录迁入当前数据集；返回 `{ok,migrated}` |
| POST | `/api/projects/<id>/import` | `{source_dir,source,split,on_conflict,add_classes}` |
| POST | `/api/projects/<id>/export_dataset` | `{output_dir,val_ratio,seed,task,include_unlabeled}`；启动整理任务 |

`split` 常用 `all/train/val`；标签 `state` 为 `all/labeled/unlabeled/pending`。`refresh=1` 使缓存失效；空标签仍算 labeled。

保存示例（坐标为像素）：

```http
POST /api/projects/demo/annotation?rel=train%2Fa.jpg
Content-Type: application/json
```

```json
{
  "width": 1280,
  "height": 720,
  "shapes": [{"type": "rect", "label": "cat", "points": [[10, 20], [100, 120]]}]
}
```

shape 类型为 `rect/polygon/obb`。严格校验失败返回 400 并保留原文件；成功清除待审阅；`shapes: []` 表示明确清空。规则见[标注编辑](03-查看与编辑标注.md#保存与校验)。

## AI 标注

| 方法 | 路径 | 关键参数 / 结果 |
|---|---|---|
| GET | `/api/projects/<id>/auto_examples` | 示例、目标、类别覆盖、问题与 `ready` 摘要 |
| POST | `/api/projects/<id>/auto_annotate` | `{mode,model,scope,conf,iou,imgsz,device,epochs,sam_class}` |
| GET | `/api/auto_annotate/status` | 运行状态、阶段、进度、日志、结果与错误 |
| POST | `/api/auto_annotate/stop` | 停止任务，保留已写入结果 |

API 默认 `mode=model`；网页默认示例学习。`mode=examples` 只允许 `scope=unlabeled`，省略模型时选本地对应任务 YOLO26n，`epochs` 为 1～200、默认 40。模型模式的 `scope` 可为 `unlabeled/all`；SAM 用 `sam_class` 指定结果类别。

示例学习阶段 `phase` 为 `preparing/learning/annotating/idle`；学习进度表示轮数，预标注进度表示图片数。`ready` 仅代表检查当时状态；完整规则见 [AI 标注](04-AI预标注.md)。

## 训练与数据整理

| 方法 | 路径 | 关键参数 / 结果 |
|---|---|---|
| POST | `/api/train/start` | `{model,no_cudnn,train,early_stop}`；`train` 为 Ultralytics 参数对象 |
| POST | `/api/train/autotune` | `{data,task,model,device,history_dir,resume,extra}`；返回参数建议与依据 |
| GET | `/api/train/status` | `running/returncode/pid/logs/log_start` |
| POST | `/api/train/stop` | 停止训练 |
| POST | `/api/dataset/scan` | `{source,task,input_dir,label_dir,classes}`；扫描标注与背景样本 |
| POST | `/api/dataset/convert` | `{source,target,task,input_dir,label_dir,output_dir,classes,val_ratio,seed,layout,include_unlabeled}` |
| GET | `/api/dataset/status` | `running/progress/logs/log_start/result/error/stopped` |
| POST | `/api/dataset/stop` | 停止整理，保留部分输出 |

`early_stop` 支持 `enabled/precision/recall/map5095/min_epochs`；`extra` 为高级参数对象。转换目标为 `yolo/labelme/both`，`layout=flat` 直接输出 YOLO 数据集根；规则见[数据整理](05-数据整理与维护.md)。

任务日志为滚动窗口，`log_start` 是首行绝对序号。客户端应整体替换窗口并用序号定位，不能按日志数组长度追加。

## 实时推理

| 方法 | 路径 | 关键参数 / 结果 |
|---|---|---|
| GET | `/api/live/sources` | 可用源、相机与默认值 |
| GET | `/api/live/stream` | `model/source/camera/conf/imgsz/device/width/height/fps`；MJPEG；文件源加 `path/loop` |
| GET | `/api/live/image` | `model/path/conf/imgsz/device`；JPEG，统计在 `X-Live-Stats` JSON 响应头 |
| GET | `/api/live/status` | `{running,stats}`，统计含 FPS、延迟、目标数、置信度与错误 |
| POST | `/api/live/stop` | `{ok,stopped}`；`stopped=false` 表示旧推理仍未退出 |

`source` 为 `realsense/webcam/file`。图片使用单次接口；切换时旧任务未退出返回 409，稍后重试。实时状态共享，见[训练与测试](06-训练与实时测试.md#实时测试)。

## 模型、文件与错误

| 方法 | 路径 | 关键参数 / 结果 |
|---|---|---|
| GET | `/api/models` | 项目与公共 `.pt` 列表，含路径、任务、所属项目、修改时间 |
| GET | `/api/fs/list?path=&ext=` | 服务端目录浏览；`ext` 如 `.yaml,.yml` |
| POST | `/api/fs/mkdir` | `{path,name}`，在父目录中新建文件夹 |
| GET | `/api/dataset/inspect?path=` | 推断格式、任务、标签目录、YAML 与类别 |

错误响应通常为 `{"error":"说明"}`：400 参数或标注无效；404 项目 / 文件不存在；409 任务冲突或实时推理忙；503 项目状态持续变化，可重试；500 未处理异常。返回 2xx 后仍应检查业务响应，停止实时任务尤其需读取 `stopped`。
