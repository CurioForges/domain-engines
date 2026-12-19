# atelier-engines

**Atelier 域:engines** —— 媒体处理与模型调用(media/ 簇 + llm/ 簇);**GPU 重型推理引擎的唯一归属**。

本迁移变体将现有引擎实现挂成独立 Kernel 进程域，入口 `python -m domains.engines`，直接使用官方 SDK。现有 BaseModel 子类动态注册为各自的消息处理器；每个引擎只有一个处理器 `engines.<Engine>`，用 `op` 区分 **load / infer / unload / batch** 四种操作、两种模式（会话与批量），见 [引擎操作契约](docs/ENGINE_OPERATIONS.md)。会话模式载入一次可连续推理、显式卸载；批量模式由引擎按显存声明与硬件自行决定并发宽度。查询和取消控制独立响应。

消息契约、动态发现和验证边界见 [Kernel 域契约](docs/KERNEL_DOMAIN.md)。不再使用原 `kernel_adapter.py` 或共享 `kernel_bridge`。现有模型实现、独立 ENV、环境构建和子进程生命周期保留；声明目录不代表已验证所有真实模型可用。

## 管线能力声明

引擎进程启动后通过 Durable `pipelines.engine_capability_snapshot` 推送自身可用的通用能力；当前声明 `translation_target_languages`，来源为 `capabilities.TRANSLATION_LANGUAGES`，不导入翻译实现或模型库。`pipelines` 可通过 Durable `engines.consumer_ready` 请求完整重放。快照字段为 `{owner_epoch, revision, capabilities}`，`owner_epoch` 是 Kernel Runtime 的 `instance_id` 字符串。

## 引擎文件组织

需要多个文件的引擎使用独立子目录，集中存放实现、模板、配置、许可、依赖清单和专有文档。
目录以 Python 包组织，由目录内的实现模块声明 BaseModel 子类；消息入口仍按引擎类名发现。
例如 [llm/ui_tars/](llm/ui_tars/README.md)。执行环境按兼容依赖聚合；标准入口为 `environments/<ENV>/<平台>/pyproject.toml` 与 `uv.lock`。引擎专有模板、许可和依赖说明仍随引擎目录保存。

## 导入约定
- 新内核接入：`domain.py` 直接使用 `atelier_sdk`；模型生命周期日志用内核 SDK 的模块级日志器 `atelier_sdk.logger`（域主进程与 worker 子进程同一调用，由 SDK 判定去向），不启动旧总线。
- 自身:相对 `from ..base import …` / `from ..llm.llm_general import …`
- 不引其他域实现；其他域通过 `engines.<handler>` 消息调用，不跨域导入模型。

## 嵌套子模块
- `media/indextts` → https://github.com/index-tts/index-tts(IndexTTS-2 声纹克隆;`git submodule update --init --recursive` 拉取)

## 权重载入纪律(本地优先 → 本地失败才兜底下载)
**所有引擎的权重载入一律经 `base.load_local_first(load, fetch=None, desc=...)`,不另起炉灶。**

1. `hf_offline()` 下调 `load()`:本地齐全 → 零联网直载(断网/网络抖动不影响);
2. 本地缺/残/坏 → `fetch()` 补齐(非 HF 源:GDrive/NGC/ModelScope/散文件);HF 源可不给 fetch,联网 `load()` 自己缺啥补啥;
3. 联网重载仍败 → 显式抛错,链上本地那次的原因。兜底在 except 块外执行(防失败那次已上卡的半成品占着显存重载 OOM)。

写法要点:
- `load` 须**幂等、返回对象**(不在里面赋 `self.*`)——它可能被调两次;
- pyannote `Model/Pipeline.from_pretrained` 遇仓不可达/gated 未授权会 **print 后返回 None 而不抛**,`load` 里必须判 None 并抛;
- gated 仓的 token 只是**下载**的前置条件,放进 `fetch` 检查,不要挡在本地载入之前;
- 读环境变量做 import 期常量的库(如 paddlex `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK`)必须在 **import 之前**设。

禁止(均为实测踩过的坑,2026-09-14):
- **运行期设 `os.environ["HF_HUB_OFFLINE"]` 当离线开关**——hub 在 import 时把它求值成模块常量、transformers 再快照一次,库 import 后改 env 什么都不变。离线只能经 `hf_offline()`(改模块属性 + `reset_sessions`)。旧 `load_hf_resilient` 的"失败后强制离线重载"正因此永不生效,已删。
- **先联网、失败再退离线**——hub 断网时每个文件先退避重试 5 次(单引擎白耗 30~110s);transformers 4.52.4 `utils/hub.py` 的断网回落分支 except 的是内置 `ConnectionError`,接不住 hub 抛的 `requests.exceptions.ConnectionError`,分词器类载入断网直接失败;gated 仓在线遇授权错误(非连接错误)也不回落缓存。
- **用"某个文件存在"预判代替载入**——文件在不等于完整/可用;以本地载入是否成功为准。

## 静音 / 停顿检测(`media/pause_detect.py`,全项目唯一实现)
任意音频 → 两路停顿区间(**音节路**给说话 / **乐句路**给音乐及其他声音),区间中点 = 切点;调用方不传参数,算法只有常数、没有阈值。
入口闸门挡物理上无声(数字静音 / 恒定底噪);"在整体里听不见"的分轨残留由手里有原混音的调用方判断。
算法、常数、验证、被否方案与迁移清单见 [docs/pause_detect.md](docs/pause_detect.md)。其它静音判定逐个迁移到此后删除。

## 目录职责

| 目录/文件 | 职责 |
|---|---|
| `__main__.py`、`header.py`、`schema.py` | 域入口、消息契约与存储声明 |
| `control/` | SDK处理器、引擎发现、能力与设置注册 |
| `execution/` | 工作进程、私有通信、批量结果与消息数据编解码 |
| `config/` | LLM配置、采集配置、语言映射 |
| `environments/` | 六份完整依赖清单、环境解析、构建与加载验收工具 |
| `tools/` | 音频、图片、视频、语言等通用操作 |
| `base/` | 引擎基类、设备管理、并发与资源生命周期 |
| `media/`、`llm/`、`collection/` | 媒体、语言模型、资讯采集引擎实现 |
| `docs/` | 设计、算法和验收记录 |

## 执行环境

控制宿主共用项目基础环境（10项直接依赖、41包闭包，排除旧发布域），模型使用六个执行环境：`hf4-media`、`speech`、`indextts`、
`hf5-media`、`flux-nunchaku`、`paddle-ocr`。完整边界见 [执行环境契约](docs/EXECUTION_ENVIRONMENTS.md)，本机逐项加载与推理证据见 [环境验收记录](docs/ENVIRONMENT_VALIDATION.md)。
项目根基础环境清单只用于域宿主；六组引擎环境分别以独立 uv 项目管理，每组包含 `linux-x86_64/` 与 `windows-x86_64/`，目录中共同保存 `pyproject.toml`、`uv.lock`、`.python-version`。当前 Python 均明确固定为 3.11.15，Windows 使用对应 PyTorch CUDA 包源，Linux 专属 CUDA 运行库保留在 Linux 锁中。

首次调用引擎或媒体工具时，宿主按操作系统和架构选择项目，自动用 uv 准备声明的 Python、按 `uv sync --locked` 安装完整依赖、执行依赖检查、准备浏览器等资源，成功后发布独立环境并继续同一次调用。用户无需逐个运行环境构建命令。已就绪且指纹匹配的环境直接复用；锁文件更新后创建新候选，保留原环境。

- `python -m domains.engines.environments.build_envs --check`：只读检查当前平台六组环境，不触发下载。
- `python -m domains.engines.environments.build_envs --env speech`：可选的提前准备；普通调用会自动执行同一流程。
- `.venvs/engine-environments.json`：按环境和平台记录解释器、锁文件指纹及 Python 版本。
- `.venvs/.python/`、`.venvs/.uv-cache/`、`.venvs/.engine-builds/`：运行时资源，不入库。
- 修改依赖后在相应平台目录执行 `uv lock` 并提交真实生成的锁文件；运行时只锁定安装，不重新解析或改写源码目录中的锁。

权重仍按各模型既有的本地优先加载规则处理。环境建成、模型加载、真实推理是分别验收的事项；引擎 active 只证明消息入口已注册。

宿主只传递 JSON 与文件引用；引擎实现、图像/音频处理及大对象编解码全部在干净执行进程内。
所有引擎必须声明 ENV；缺环境显式失败，不回落主环境。组合引擎跨环境也经同一私有执行协议。

## 内部消息来源

处理器不按 `source_domain` 设置业务来源白名单。`consumer_ready` 保留 `consumer_epoch` 格式校验；`cancel` 按 `call_id` 取消排队或执行中的调用，重复取消保持幂等。来源继续用于审计和进度回传目标推导，消息身份、参数形状、进度范围及目标合法性校验保留。

## 视频源探测

新建任务输入使用 `engines.probe_source`：只读探测远端单视频 URL 或本地 C4 视频对象，复用本域采集设置，不下载媒体、不调用模型、不占重推理锁。完整输入/结果/错误契约见 [SOURCE_PROBE.md](docs/SOURCE_PROBE.md)。

公开处理器的 C4 文件字段、批量示例与调用方迁移清单见 [C4 文件契约](docs/plans/c4-file-contracts.md)。
