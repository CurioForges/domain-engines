# 引擎执行环境契约

控制宿主使用项目基础环境。模型和媒体工具通过引擎域私有工作进程执行，宿主不导入模型、音视频处理或大对象解码库。跨域调用仍走 Kernel SDK 消息。

## 项目组织

六组环境为 hf4-media、speech、indextts、hf5-media、flux-nunchaku、paddle-ocr。每组下的 linux-x86_64/ 和 windows-x86_64/ 是独立 uv 项目，各自包含 pyproject.toml、uv.lock、.python-version。当前精确 Python 版本为 3.11.15。旧的平铺 requirements 清单已迁移；新锁文件均由 uv 实际解析生成，不手工编造。

Windows 使用匹配的 CUDA PyTorch 包源和 Windows wheel；其 PyTorch wheel 提供平台运行库，因此不会直接安装 Linux NCCL 等发行包。Linux 保留原依赖基线。平台项目分别约束自己的操作系统、架构与 Python 版本，锁文件生成成功不等于 GPU 模型已完成加载或推理验收。

## 首次调用与发布

WorkerSession 和 BaseModel 的跨环境入口统一调用 ensure_python：选择当前平台项目，比较注册表的锁定指纹与 Python 版本；缺失或过期时，在工作线程自动构建。构建按声明准备 uv 管理的 Python，再在 .venvs/.engine-builds/ 的新候选执行 uv sync --locked、依赖检查和启动身份验证，准备必需资源后原子发布注册表，继续原调用。

指纹包含 pyproject.toml、uv.lock、.python-version 和平台。已有环境不被原地改写。构建中若声明发生变化，候选不发布。源码项目目录中不创建 .venv，不在运行时生成或更新 uv.lock。共享基础 .venv、旧执行环境与权重均保留。

同进程并发调用共用一次构建；不同进程通过系统文件锁串行发布并重新检查就绪状态。取消停止等待或安装进程；失败保留旧注册表，返回明确错误与有界安装诊断，不忽略依赖、不修改上游元数据、不回落主环境。构建输出作为普通事实日志由引擎域转发至 Kernel，不填写生命周期 phase；Worker 阶段通过现有 progress 和 engines.execution 遥测上报。

## 隔离与回收

每次执行使用目标环境解释器启动干净进程，不继承 Kernel IPC 身份、PYTHONPATH 或宿主 site-packages。Windows 通过实际 Python PID 复制 socket，绑定专用 Job Object 回收后代；POSIX 使用独立 socket 描述符和进程组。Windows 虚拟环境启动器的 PID 与实际 Python PID可能不同，审计记录实际执行 PID。

所有模型、引擎通用工具和大对象编解码保留在执行进程内。组合引擎跨 ENV 的子引擎仍使用独立执行环境；共享环境不改变域级串行执行和 GPU 互斥。

## 交付与验收

变体 sdk/ 中随仓库提供 atelier-core 和官方 SDK wheel，平台项目通过相对路径引用并锁定其哈希。用户准备基础环境并启动服务后，由真实引擎调用触发剩余环境准备。需具备访问锁定包源和模型来源的网络及相应授权；CUDA 硬件和驱动属于运行前提。

--check 只读查询，不触发构建。锁文件解析、冷环境安装、工作进程身份、真实结果回执、GPU 加载与完整推理分别记录证据。历史 Linux 加载记录仍见 ENVIRONMENT_VALIDATION.md，不作为 Windows 模型验收。
