# 引擎消息处理器：两种模式、四种操作

每个引擎只有**一个处理器** `engines.<Engine>`，消息用 `op` 区分四种操作：

| op | 语义 | 载入 | 卸载 | 占用执行槽位 |
|---|---|---|---|---|
| `load` | 载入模型并建立会话 | 1 次 | 否（保持） | 是，直到 unload |
| `infer` | 推理；有会话则复用 | 会话内 0 次；无会话时 1 次 | 会话内不卸载；无会话时立即卸载 | 会话已占用；无会话时本次占用 |
| `unload` | 关闭会话、卸载模型 | — | 1 次 | 释放 |
| `batch` | 一次发一批 item，**并发宽度由引擎决定**（多阶段引擎直接拒绝） | 见下 | 批次结束即卸载 | 本次占用 |

## 统一预热处理器

引擎域提供 `engines.prewarm`，与启动器统一约定一致：

```json
{}
→ {"started": 8}
```

```json
{"targets": ["speech", "fara"]}
→ {"started": 1}
```

- `targets` 省略 = 本域全部目标；兼容旧载荷 `envs`（空数组 = 全部）；
- 引擎域接受 profile 名或引擎名；
- 立即返回，不阻塞请求；环境在后台按队列构建；
- 已 building/ready/failed 的目标重复调用返回 `started: 0`；
- 已就绪时不重复写 ready 日志；只在真正构建成功时写一次；
- 每个目标固定日志前缀：`[PREWARM] <target> building|ready|failed`，并带
  `layer=ENGINES`、`phase=env`、`env=<profile>`；
- 失败只记日志，不抛处理器错误。

## 观察独占执行槽

引擎域是全局独占执行槽，不属于某个 `job_id`。无参数查询 `engines.inspect` 即可观察当前槽：

```json
{}
→ {
  "slot": {"state":"idle","active":0,"running":0,"queued":0,"inference_concurrency":1},
  "executions": []
}
```

按任务审计仍可传 `job_id`；完整历史用 `log_state=true`。

## 模式一：单次推理（会话）

调用方先 `load` 一次，随后连发多条 `infer` 复用同一个已载模型，任务结束发 `unload`。

```json
{"op":"load","init":{}}
→ {"op":"load","session_id":"FaraEngine:publishers","engine":"FaraEngine","device":"cuda:0","pid":1234,"reused":false,"infers":0}

{"op":"infer","kwargs":{...}}
→ <引擎返回值>                       // 复用已载模型，不重新载入

{"op":"unload"}
→ {"op":"unload","released":true,"session_id":"FaraEngine:publishers","infers":7}
```

- 会话按 **(来源域, 引擎)** 唯一；同一来源域重复 `load` 幂等返回已有会话（`reused:true`）。
- `load` 占用引擎域唯一的执行槽位，`unload` 才释放；期间其他重引擎调用排队或超时。
- **`unload` 成功回执 = 会话已注销 + 引擎已卸载**：这两件事由引擎域保证，调用方拿到回执即可，
  不需要在回执之外再自行校验会话状态；调用方只在收到成功回执后清自己的本地会话记录。
- **来源域下线或代际变化时自动卸载**：引擎域订阅域状态快照，会话所属域不再 active、或
  `instance_id` 变化（来源域重启）即关闭会话并释放槽位；`ping().sessions[].owner_instance` 可观察归属代际。
- 不带 `load` 直接 `infer` 仍然可用：一次性载入→推理→卸载（保持既有调用方行为）。
- 取消沿用 `engines.cancel {call_id}`；`unload` 幂等。

## 模式二：批量

一次消息发整批 item，**调用方不选择并发方式**：

```json
{"op":"batch","items":[{"kwargs":{...}},{"kwargs":{...}}],"collect_errors":true}
→ [逐项结果…]   // 顺序与 items 一致
```

引擎域按引擎自身声明与硬件决定宽度 k，**且单卡至多一个实例**：

1. `CPU_ONLY` → k=1（按卡复制无意义，内存预算未校验前不并发）；
2. `MULTI_STAGE=True` → k=1，并且**整个批量操作被拒绝**（`MULTI_STAGE_NO_BATCH`）；
3. `MODEL_PARALLEL=True` 或 `VRAM_GB >` 单卡容量 → k=1，由引擎内部接管分片（`device_map=balanced` 等）；
4. 其余 → k=`min(可用卡数, item 数)`，**每张卡一个独立实例**；
5. 多 worker 时每个子进程在启动前被钉到唯一一张卡（`CUDA_VISIBLE_DEVICES`），引擎即使忽略 `device_id` 也落不回别的卡；单 worker 不钉卡，允许引擎自己跨卡。
6. `collect_errors=false`（默认）时任一失败即抛错；`true` 时逐项返回成功/错误，不中断其余项。

**多阶段引擎（`MULTI_STAGE`）**：一次推理内部顺序加载多个模型阶段（ImageGen 的编码→去噪→解码、UITars 的视觉→语言、Cover 的 OCR→视觉→擦字→编码→扩散）。编排器本身通常不载权重（`VRAM_GB=0`），各阶段自己占卡、自己校验显存。这类引擎：

- 不接受 `op='batch'`——逐项批量会把每个阶段重复载入 N 次；正确用法是把多个目标放进单次 `kwargs`（如 `ratios=[...]`），或由管线串行多次调用；
- 不能被按卡复制（`map_concurrent` 显式调用同样拒绝）；
- 其子引擎日志与调用共用同一 `call_id`，前端按调用聚合成一张卡 + 若干子卡（见 `docs/ENGINE_MULTISTAGE_LOGS.md`）。

**弃用引擎（`DEPRECATED`）**：非空字符串即弃用原因。当前没有弃用引擎——`CoverEngine` 与 `UITarsEngine` 已随链路切换删除，不再注册。

**显存声明的语义**：只用于（a）载入前的空闲显存准入，（b）判断该引擎是否需要自己跨卡分片（声明 > 单卡容量）。
它**不**用于在同一张卡上塞多个实例——需要单卡多实例的引擎由自己在进程内解决。

`batch` 与 `load`/`unload` 互不相关：它自己起进程、自己结束，不复用会话。

## 约束与边界

- 同一消息不允许 `items` 与 `args`/`kwargs` 同时出现。
- 幂等指纹包含 `op`、`init`、`args`、`kwargs`、`items`；相同 `call_id` 换参数会报冲突。
- `ping` 暴露 `execution_slot_held` 与当前 `sessions`，可直接观察会话占用。
- 会话模式让"一次任务多次推理"只付一次载入；批量模式让"一批独立任务"铺满硬件。二者互补，不可混用。

## 调用来源与重推理策略

- 引擎域对**所有域**开放：任何域都可以调用 `engines.<Engine>` 的 `load / infer / unload / batch`，不再限制“仅管线上下文”。
- 执行槽位仍是域内唯二串行点：`load` 会话会持续占用槽位直到 `unload`；非会话 `infer` / `batch` 在调用期间占用。
- `HEAVY_INFERENCE` 只用于载入前的显存准入检查与观察语义，不再作为调用来源限制；`GCP_ALLOW_HEAVY_OUTSIDE_PIPELINE` 仅保留兼容。

## spaCy 依赖与语种模型自动补全

- `SplitPredictorEngine.supports()` / `engines.split_support` 会在缺包、缺模型时自动补全：spaCy 缺失则 pip 安装；对应 sm 模型从官方发布下载 wheel，解压到 `<models_dir>/spacy/`。
- 中文/日文模型额外补装分词依赖（`spacy-pkuseg` / `sudachipy` + `sudachidict_core`）。
- 下载失败（离线、网络异常）时 `supported=false`，管线沿用既有降级路径跳过语法切分，不阻断任务。

## LLM 客户端超时策略

- **本地 Ollama（loopback、未带 /v1）不设任何超时或执行预算**：`/api/tags` 探测、chat/生成、重试预算、卸载等待都不受限；模型冷加载/长生成需要多久就等多久，取消由调用方的取消探针负责。
- **远端 API（OpenAI 兼容网关/云模型）保留超时**：默认 `timeout=300s`、`retry_budget=300s`，由设置项控制。
- `cloud_term_translator` 这类明确的网络服务继续显式传 timeout。

## 来源探测的常驻元数据 worker

- `engines.probe_source` 不再每次起进程：首次探测懒启动一个 **CPU-only** `WorkerSession`，之后复用同一 worker（设置变化或进程死亡时自动重建）。
- 探测不参与模型执行锁，`source_probe_slots=1` 保证同一 worker 上的请求串行；超时/取消时丢弃并重建 worker。
- 本地文件走 ffprobe，远端 URL 走 yt-dlp 元数据；两种都只读，不下载媒体、不载模型。
- 关闭域时 `stop_work` 会关闭该常驻 worker。

## 轻量工具的单进程常驻 worker

- 所有轻量工具（probe_source / probe_media / split_support / extract_audio / image_tool / 视频切片与合流等）共用**一个**常驻工具进程（`ToolWorker`），不再按调用 spawn 进程。
- 调用方各自异步等待；同一时刻只有一个工具请求在进程内执行，后续请求自然排队（不设额外的并发信号量/上限）。
- 工具调用**不占用模型执行槽位**；只有模型调用仍走 execution slot 与独立 worker。
- 进程死亡、运行时设置变化、取消或超时后丢弃并按需重建；`stop_work` 关闭该 worker。
- 回收按**内存**而不是时间：一次调用结束（=没有任务）时若 worker RSS ≥ `ATELIER_TOOL_WORKER_MAX_RSS_MB`（默认 500 MB），立即关闭旧进程并重启一个新进程；阈值内不重启。

## 本地执行不再设墙钟超时

- 视频来源探测：取消 45s 上限；需要中止时走 `engines.cancel`（探测进入 `active`，取消后返回 `CANCELLED`）。
- worker 启动握手、释放确认：取消 30s 墙钟，改为**存活判定**——进程退出立即报错，进程活着就一直等。
- `nvidia-smi` 查询：取消 5s 上限。
- `ffprobe`（`FfmpegTool.probe_video_stream`）：改为可 kill 的 `Popen` + 0.2s 轮询，不设墙钟；取消时 kill 子进程，常驻工具进程被杀时随作业树回收。`source_probe` 的本地 ffprobe 同样不设超时。
- 远端网络请求（LLM、云端翻译、news、YouTube、权重下载、pip 安装）继续保留各自超时。

## 批量进度回传是旁路

- 引擎批量执行时把 `done/total` 投递给 `progress.target`（管线为 `pipelines.engine_progress`）。
- 该投递为**异步 fire-and-forget**：不等待、不设超时；失败静默丢弃，不记日志，也绝不会打断/判失败正在执行的推理。
- 管线侧仍按 `job_id + message_id + attempt` 校验迟到消息，语义不变。

## 纯服务引擎的常驻 worker

- `LLMBaseEngine / LLMGeneralEngine / TranslationEngine / EmbeddingEngine / CuratorEngine / DirectorEngine / NewsCollectEngine`
  只调外部服务、不加载本地权重：共用一个常驻 `ServiceWorker` 进程，每次调用仍走 `open → infer/map_concurrent → unload`，但进程复用、不再每次 spawn。
- 与工具 worker 不同：这些调用**仍占用引擎执行槽位**（`execution_slot`），与模型推理保持串行约束；会话模式（load/infer/unload）仍由会话自己持有 worker。
- 内存回收与工具 worker 相同：单次调用结束后 RSS ≥ `ATELIER_SERVICE_WORKER_MAX_RSS_MB`（默认 500 MB）时回收并立即重启。

## 引擎日志字段约定

所有引擎日志统一通过 `base/kernel_logging.py` 出域，字段固定为：

| 字段 | 约定 |
|---|---|
| `layer` | 固定 `ENGINES` |
| `component` | 引擎类名（子组件如 `LLMClient` 保留自己的组件名） |
| `phase` | 调用边界 `call:<start|finish|fail|cancel>:<call_id>`；周期 `load/infer/tool/download/stage:<...>:<call_id>`；其它日志 `scope:<kind>:<call_id>` |
| `key`/`frac` | 仅实时进度使用，key 形如 `call:<call_id>` |

- 没有显式 phase 的引擎内部日志，若当前有 call_id，会自动补 `scope:detail:<call_id>`；
- 没有 component 时自动用 worker 身份（引擎类名）填充；
- 前端按 `(source_domain, phase.id)` 归组：一次引擎调用一张卡，载入/执行/阶段作为子周期，其余日志进卡片记录。
