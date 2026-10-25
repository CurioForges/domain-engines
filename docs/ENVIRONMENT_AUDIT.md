# 引擎域环境调查与聚合建议

日期：2026-10-23。对象：`/home/Architecture/atelier-reel-solo-kernel/domains/engines` 的当前磁盘代码与安装环境。本文是调查及设计建议，不是已部署结果。

## 1. 结论与边界

目标应明确为：**主进程承担消息、队列、审计、取消、资源调度；所有推理和媒体处理进入对应子环境。主进程不导入 Torch、Transformers、Diffusers、Paddle、NumPy、PIL、OpenCV 等执行库。**

扫描到 **34 个 BaseModel 派生类声明**，包含外部服务客户端及组合引擎，并不等于 34 个独立模型。当前 **13 个声明 ENV，分属 6 个已安装子环境；21 个未声明 ENV，依赖主环境**。部分未声明 ENV 的引擎会起子进程，但仍使用主解释器，不能算依赖隔离。声明/安装数量不代表这些引擎都已通过真实推理。

建议先按 **1 个轻量控制环境 + 6 个共享执行环境** 设计和迁移。六组已经覆盖所有引擎及工具，不为每个模型建环境。另有一个可将六组压至五组的候选方案，已通过依赖解析，但涉及 Torch 加载行为变化，尚不能当作已可替换的运行基线。四组方案需要继续证明 FLUX/Nunchaku 与现代 HF 栈的实际兼容性。

**因此，6 是当前建议的实施分组数，不是已证明的数学最小值；5 是有解析证据的进一步合并候选。** 不能为凑数量，把未经过真实模型验收的组合说成“全部引擎最舒适”。

本轮只读取源码、安装元数据和官方资料，并生成临时解析结果；没有安装/卸载现有环境，没有加载模型，没有重启、提交、推送或修改启动配置。

## 2. 当前环境实况

以下版本来自各环境自己的 `importlib.metadata`，没有导入模型库或初始化 CUDA。

| 环境 | 包数 | Torch | torchaudio | torchvision | Transformers | NumPy | librosa | soundfile | Diffusers |
|---|---:|---|---|---|---|---|---|---|---|
| host | 125 | 2.5.1 | 2.5.1 | — | — | 2.4.6 | 0.11.0 | 0.14.0 | — |
| indextts | 152 | 2.8.0+cu128 | 2.8.0+cu128 | — | 4.52.1 | 2.2.6 | 0.10.2.post1 | 0.13.1 | — |
| clearvoice | 82 | 2.5.1 | 2.5.1 | 0.20.1 | — | 1.26.4 | 0.10.2.post1 | 0.12.1 | — |
| nemotron | 77 | 2.5.1 | — | — | 5.18.0 | 1.26.4 | 0.11.0 | 0.14.0 | — |
| uitars | 58 | 2.5.1 | — | 0.20.1 | 4.52.4 | 1.26.4 | — | — | — |
| qwen21 | 66 | 2.5.1 | — | 0.20.1 | 5.17.0 | 1.26.4 | — | — | 0.41.0.dev0 |
| speech | 191 | 2.6.0 | 2.6.0 | — | 4.52.4 | 1.26.4 | 0.11.0 | 0.14.0 | — |

补充：

- speech：NeMo 3.0.0、SpeechBrain 1.1.1、pyannote.audio 3.1.1、PyArrow 25.0.1。
- clearvoice：ClearVoice 0.1.2。
- qwen21：Diffusers 固定提交 `0377f0c1b34e3ff313d41edad1bd79c2ed8bb5ec`，PEFT 0.21.0。
- indextts：采用现有上游锁导出的完整包集；HF Hub 0.35.0、protobuf 3.19.6。
- 主环境 HF Hub 为 2.2.0，当前并没有安装 Transformers、Diffusers、pyannote、Paddle、Nunchaku、wtpsplit 等多项总清单依赖。
- 对总清单逐项比较，主环境缺少 45 项声明的 distribution，包括 10 个 spaCy 语种模型。该数字按 distribution 计，不是引擎故障数量。
- 七个环境已安装包的基础元数据依赖检查均未发现版本不满足；这不覆盖全部 extras、ABI、运行时 API、权重加载和真实推理。
- 主环境 Torch 2.5.1 与 NumPy 2.4.6 的 CPU 数组互转探查成功，不能仅凭版本号断言二者 ABI 冲突。

## 3. 全部引擎映射

`主环境依赖` 表示没有独立 ENV，不表示权重一定加载在主进程。

| 引擎声明 | 实际职责/依赖 | 当前环境声明 | 建议环境 | 源码（相对本域） |
|---|---|---|---|---|
| `CuratorEngine` | 新闻筛选与整理；外部 LLM 组合调用 | `主环境依赖` | `hf4-media` | `llm/curator.py` |
| `DirectorEngine` | 内容策划；外部 LLM 调用 | `主环境依赖` | `hf4-media` | `llm/director.py` |
| `EmbeddingEngine` | 外部向量服务、NumPy 后处理 | `主环境依赖` | `hf4-media` | `llm/embedding.py` |
| `LLMBaseEngine` | 外部 LLM 客户端基类（当前为可执行声明） | `主环境依赖` | `hf4-media` | `llm/llm_base.py` |
| `LLMGeneralEngine` | 通用外部 LLM 调用 | `主环境依赖` | `hf4-media` | `llm/llm_general.py` |
| `SentenceSegmentEngine` | SaT / wtpsplit 2.2.1 语义切句 | `主环境依赖` | `hf4-media` | `llm/sentence_segment.py` |
| `SplitPredictorEngine` | spaCy 句法及语种模型 | `主环境依赖` | `hf4-media` | `llm/split_predictor.py` |
| `TranslationEngine` | 翻译与术语处理；外部 LLM | `主环境依赖` | `hf4-media` | `llm/translation.py` |
| `UITarsEngine` | UI-TARS-1.5-7B；Qwen2.5-VL + 官方解析器 | `uitars` | `hf4-media` | `llm/ui_tars/engine.py` |
| `CoverEngine` | 封面组合编排，跨 OCR、擦字与图像执行环境 | `主环境依赖` | `hf4-media（仅编排/图像处理；子步骤按各自环境分派）` | `media/cover.py` |
| `FireRedDiffuseEngine` | FireRed GGUF 扩散 + Lightning LoRA | `主环境依赖` | `hf5-media` | `media/cover_image/diffuse.py` |
| `QwenImageTextEncodeEngine` | FireRed 配套 Qwen2.5-VL 文本/图像条件编码 | `主环境依赖` | `hf5-media` | `media/cover_image/text_encode.py` |
| `DemucsEngine` | Demucs 4 音轨分离 | `主环境依赖` | `hf4-media` | `media/demucs.py` |
| `IndexTTSEngine` | IndexTTS-2.5 配音；上游完整锁定环境 | `indextts` | `indextts` | `media/indextts_tts.py` |
| `LangIdEngine` | NeMo EncDecSpeakerLabelModel 语言识别 | `speech` | `speech` | `media/lang_id.py` |
| `Nemotron3DiarizationEngine` | Transformers 原生 Nemotron-3 说话人分离 | `nemotron` | `hf5-media` | `media/nemotron_diarization.py` |
| `OverlapDetectEngine` | pyannote 3.1 重叠语音检测 | `speech` | `speech` | `media/overlap_detect.py` |
| `PaddleOCREngine` | PaddleOCR 3.7 / PP-OCRv6 | `主环境依赖` | `paddle-ocr` | `media/paddle_ocr.py` |
| `QwenImage21DecodeEngine` | Qwen-Image-2.1 VAE 解码 | `qwen21` | `hf5-media` | `media/qwen_image21/decode.py` |
| `QwenImage21DenoiseEngine` | Qwen-Image-2.1 扩散去噪 | `qwen21` | `hf5-media` | `media/qwen_image21/denoise.py` |
| `ImageGenEngine` | Qwen-Image-2.1 全流程组合 | `qwen21` | `hf5-media` | `media/qwen_image21/image_gen.py` |
| `QwenImage21TextEncodeEngine` | Qwen-Image-2.1 / Qwen3-VL 条件编码 | `qwen21` | `hf5-media` | `media/qwen_image21/text_encode.py` |
| `RapidOCREngine` | RapidOCR ONNX Runtime CPU OCR | `主环境依赖` | `hf4-media` | `media/rapid_ocr.py` |
| `RifeEngine` | RIFE 插帧；自有多卡进程池 | `主环境依赖` | `hf4-media` | `media/rife.py` |
| `SingingDetectEngine` | SpeechBrain BEATs 唱说检测 | `speech` | `speech` | `media/singing_detect.py` |
| `SlideEngine` | Playwright 页面渲染与 FFmpeg | `主环境依赖` | `hf4-media` | `media/slide.py` |
| `SpeakerEngine` | pyannote speaker-diarization-3.1 | `主环境依赖` | `speech` | `media/speaker.py` |
| `SpeakerEmbeddingEngine` | pyannote 声纹、torchaudio | `speech` | `speech` | `media/speaker_embedding.py` |
| `SpeechSegmentEngine` | SHAS / XLS-R / Wav2Vec2 语音分段 | `speech` | `speech` | `media/speech_segment.py` |
| `SpeechSeparationEngine` | ClearVoice 0.1.2 / MossFormer2 SS16K | `clearvoice` | `hf4-media` | `media/speech_separation.py` |
| `TextEraseEngine` | FLUX.1-Kontext + Nunchaku 1.0.1 | `主环境依赖` | `flux-nunchaku` | `media/text_erase.py` |
| `SileroVadEngine` | Silero VAD，Torch CPU | `主环境依赖` | `hf4-media` | `media/vad.py` |
| `WhisperEngine` | openai-whisper 全文件 ASR（不是 WhisperX） | `主环境依赖` | `hf4-media` | `media/whisper_asr.py` |
| `NewsCollectEngine` | 新闻采集、去重、向量与 LLM 编排 | `主环境依赖` | `hf4-media` | `news_collect.py` |

### 非 BaseModel 的执行入口也要迁移

- `audio_ops.py`、`video_ops.py`、`image_ops.py`：音频分析、停顿、响度、裁切、混轨、视频批处理、图片处理。
- `llm_ops.py` / `cloud_term_translator.py`：云端术语翻译客户端。
- `youtube_ingest.py`、FFmpeg 包装：采集、转码、探测、合流。
- 这些工具统一使用 `hf4-media` 的执行进程即可，不因“不是模型”留在主进程，也不单独增加一套工具环境。FFmpeg/ffprobe、Node、浏览器、rubberband 等系统程序仍需单独清点版本，venv 不会隔离它们。
- spaCy 的 10 个语种模型及 Playwright 浏览器资产需要随部署清单管理；下述依赖解析没有下载或验收这些模型/浏览器资产。

## 4. 六个共享执行环境

| 环境 | 承接范围 | 版本与边界建议 | 证据/待验收 |
|---|---|---|---|
| `hf4-media` | 18 个声明：UI-TARS、ClearVoice、Whisper、Demucs、RIFE、Silero、SaT、spaCy、RapidOCR、外部 LLM/向量/新闻、Slide、Cover 编排；另承接通用工具 | Torch/Audio 2.5.1、Vision 0.20.1、Transformers 4.52.4、NumPy 1.26.4；ClearVoice 原生要求 librosa 0.10.2.post1 / soundfile 0.12.1 / OpenCV 4.10.0.84；Hub <1 | 核心 Python 包并集已解析成功，152 包；未安装、未推理。复用 ClearVoice 的上游音频版本，不修改其包元数据或省略依赖。UI-TARS 仍须真实截图推理验收 |
| `speech` | 6 个声明：LangId、Overlap、Singing、SpeakerEmbedding、SpeechSegment，加原主环境 Speaker | Torch/Audio 2.6、Transformers 4.52.4、NumPy 1.26、pyannote 3.1.1、NeMo 3、SpeechBrain 1.1.1；保留兼容的 PyArrow 25 | 已有环境承接五个声明；新增 Speaker 及完整组合需要模型验收。NumPy 1.x 来自 pyannote 3.1 实际 API 约束，不能让 Arrow 等间接依赖把它升级到 2.x |
| `indextts` | IndexTTS-2.5 | 保留上游完整锁：Torch 2.8 cu128、Transformers 4.52.1、NumPy 2.2.6、soundfile 0.13.1 等 | 保持完整既有模型基线，不为了合并而改上游锁 |
| `hf5-media` | 7 个声明：Qwen-Image-2.1 四个、Nemotron-3、FireRed 扩散和条件编码两个 | 候选 Transformers 5.18、NumPy 1.26；保留 Qwen 固定 Diffusers 提交、PEFT 0.21；**Torch/Audio 2.6、Vision 0.21 为优先候选**，遵守该 Diffusers `[torch]` extra 的 >=2.6 声明 | 现有 qwen21 是 Torch 2.5.1 + TF 5.17，nemotron 为 Torch 2.5.1 + TF 5.18；需联合升级/加载验收，未声称已经可合并。FireRed 还使用 Diffusers 私有 helper，需检查签名与产物 |
| `flux-nunchaku` | TextErase / FLUX.1-Kontext | Nunchaku 1.0.1，匹配 Torch 版本的官方二进制；以现有 torch2.5 wheel 起步；官方要求 TF >=4.53.3、Diffusers >=0.35.1、Accelerate >=1.9、PEFT >=0.17 | 与固定 TF4.52.4 环境确实冲突。先使用同版本官方支持栈；具体 TF4.x/Diffusers 锁要以完整加载与抹字结果确定，不能把这里的下限当作最终已验证锁 |
| `paddle-ocr` | PaddleOCR / PP-OCRv6 | PaddleOCR 3.7、Paddle 3.3.1 为现有清单起点，PaddleX 配套锁；正确选择 CPU 或 GPU 发行包；不与 Torch CUDA 动态库共进程 | 当前 CPU 发行包并不能证明 `use_gpu=True` 可用；oneDNN 问题须在独立环境重现、选版本修复并比较结果，不能仅删开关 |

### 为什么不另外拆“CPU 环境”和“客户端环境”

设备选择不等于依赖冲突。spaCy、RapidOCR、媒体工具和远端客户端目前没有证据必须额外独立；可复用 `hf4-media`，由不同干净进程按需导入。CPU 工作进程屏蔽 CUDA，不因环境安装了 Torch 就申请 GPU。共享安装环境也不意味着把所有库加载进同一进程。

### 能否继续减到五个

已实际解析另一组候选：将 `hf4-media` 与 `speech` 合并，统一 Torch/Audio 2.6、Vision 0.21、TF4.52.4、NumPy1.26，并保留 ClearVoice 的 librosa0.10.2.post1 / soundfile0.12.1。NeMo 的上游最低要求 librosa>=0.10.1，**现有本地 librosa==0.11 的钉版不能单独证明二者不可合并**。该并集解析成功，共 251 包。

但有一个具体运行时风险：Torch 2.6 改变 `torch.load` 默认行为。已安装 Demucs `states.load_model` 读取带 `klass` 的序列化 package，且调用 `torch.load(path, 'cpu')` 没有明确加载策略；ClearVoice 的 `networks._load_model` 也未明确指定。包解析成功不足以证明原权重可以原样加载。

五组方案只有在以下条件都满足后才能替换六组：

1. 对可信官方权重采用明确、局部、符合上游格式的加载方案；不用全局 monkey patch、全局关闭限制或修改已安装包来掩盖问题。
2. UI-TARS、ClearVoice、Demucs、Whisper、RIFE、pyannote、NeMo 等完整加载/执行通过，产物和性能不退步。
3. 保留模型算法、所需加速能力和完整功能，不因合并换更弱模型、丢分支或静默回落。

进一步四组的方向是验证 `flux-nunchaku` 能否并入 `hf5-media`。Nunchaku 的声明只有 TF 下限，不足以证明它不能用 TF5；但它依赖 Diffusers 具体模型实现及 CUDA 扩展，仅凭元数据也不足以认定兼容。当前没有这组的完整解析/加载证据。

## 5. 已发现的冲突、遗漏与降级

### 5.1 确定存在的问题

1. **总清单自相矛盾。** 总清单 TF==4.52.4，但官方 Nunchaku v1.0.1 要 TF>=4.53.3、Accelerate>=1.9。源码“附加 CUDA 内核、不动 Transformers 主栈”的注释不符合这版官方依赖声明。
2. **无版本 Git 依赖污染未来装配。** 总清单引用 WhisperX Git main；调查当时官方 main 要 Torch~=2.8、NumPy>=2.1、pyannote>=4，而总清单又固定 Torch2.5.1、pyannote3.1.1。当前 WhisperEngine 实际用 `openai-whisper`，本域实现中未找到 WhisperX/Faster-Whisper/CTranslate2 的执行调用；不能为未使用的旧声明额外建环境。
3. **NumPy2 的具体 API 风险。** 安装的 pyannote.audio3.1.1 `core/inference.py` 在函数默认参数使用 `np.NaN`，NumPy2 已移除该别名；主环境 NumPy2.4.6 + OpenCV5，不适合直接补装这版 pyannote。该问题与“所有 Torch2.5 都不能用 NumPy2”是两回事。
4. **主环境与总清单漂移。** 缺 45 项 distribution；环境看起来启动正常，不代表各推理处理器可用。
5. **旧依赖残留。** 未发现当前引擎对 OpenVoice、MeloTTS、PANNs、JinaClip 的实际调用；IndexTTS 文档仍提到 MeloTTS 对词典的副作用。移除前须检查部署/辅助脚本消费关系，但它们不应凭旧注释自动进入所有运行环境。

### 5.2 需要区分的问题

| 现状 | 分类 | 处理原则 |
|---|---|---|
| Paddle 强制 `enable_mkldnn=False` | 已记录的运行时 bug 绕过，CPU 性能损失 | 专属环境找可工作的版本组合，实测恢复加速；隔离本身不会自动修好 |
| Paddle 默认 CPU，同时标 HEAVY，清单又只写 CPU 包 | 声明与可选设备路径不完整 | 明确支持的设备及发行包，不能静默把 GPU 请求转 CPU |
| RIFE OOM 后线性像素混合 | 资源不足导致算法/质量回退 | 不冒充神经插帧成功；按显存控制并发、排队或显式失败，保留真实推理路径 |
| ClearVoice 自定义连续分块/声道对齐 decode | 原算法修复 | 不能当成环境冲突补丁一并删掉 |
| FireRed GGUF、Lightning、VAE tiling | 当前模型/显存/速度策略 | 不凭“环境拆开”就认定要取消；是否改精度另以质量目标和显存实测决定 |
| SHAS 截取编码器层 | 具体模型算法 | 不是依赖降级，保持原算法 |
| 合法兼容版本锁，例如旧 pyannote 对 NumPy1 的要求 | 模型支持边界 | 不以“最新包”替代“完整适配”；也不修改上游要求来强行合并 |

## 6. 只分 venv 仍然不够：必须修正的隔离边界

### 主进程入口

- `catalog.discover()` 已用 AST，方向正确；但 `EngineDeclaration.load()` 仍在主进程 import 实现，`domain.invoke` 随后构造引擎对象。应让宿主仅持有模块名、类名、ENV、纯参数。
- `build_envs.discover_envs()` 当前用 pkgutil/importlib 导入所有模块，失败则跳过；会被缺库影响发现完整性，也会把执行库带进主进程。改为 AST/显式声明扫描，缺环境显式报告。
- `domain._capability_snapshot()` 为静态语种表导入 TranslationEngine；应改读无执行依赖的静态能力数据。

### 干净启动工作进程

使用目标环境自己的 Python **直接 exec 新进程**，进入轻量 worker 后才导入指定引擎、构造、加载、推理、保存结果、释放资源。不要先在宿主构造模型，再通过 cloudpickle 把实例和父环境路径送入子进程。不要依靠事后替换 site-packages 修复已经发生的导入。

`ENV` 必须覆盖所有执行入口，不再由 HEAVY/CPU 标志决定“是否值得隔离”。这些标志只用于资源调度。`ENV` 缺失/未就绪应报错，不回落主环境；环境构建使用独立构建进程，发布前预建，运行期是否自动补建由部署策略明确。

### 消息数据与工具

- `message_data.EngineData.encode/decode` 会在调用方导入 Torch、NumPy、PIL。大对象转换、文件读写应在生产/消费 worker 内完成；宿主只校验和转发 JSON、路径引用及元数据。保持现有对外 `$engine_data` 消息形状，不把 Tensor/ndarray/PIL 或实例 pickle 回宿主。
- `_audio_tool` 当前在宿主线程调用音视频函数；改为工具 worker。
- `best_device`、`reclaim_memory` 中的 Torch 路径只能在 worker 使用；宿主显存查询用已有 nvidia-smi 路径，失败显式报告，不能为查设备再次 import Torch。
- 清理、异常、取消、批量执行等冷门分支也必须遵守同样边界。

### 组合引擎与并发

- Cover 的编排/图片处理可在 `hf4-media` worker；Paddle、FLUX、FireRed 阶段必须分别分派到各自 ENV。不要因组合类内部直接构造子引擎而把子环境重新拉回同一解释器。
- 内部阶段分派不应在持有 `EngineDomain.execution` 全局锁时，通过本域消息再次排队同一把锁，否则可能自锁。需明确一次逻辑调用及内部阶段的资源租约；跨域调用仍只走内核消息。
- ImageGen 四阶段都在 hf5-media，可在同一执行环境内顺序管理加载与释放。
- RIFE 自管多进程池，外层工作进程应允许创建子进程；保留其池语义并按显存管理数量，不能套 daemon worker 后直接复用旧路径。
- 同环境可服务多个引擎，但进程和资源租约按调用管理；不因共享安装目录就常驻所有模型或扩大并发。

## 7. 主环境如何收敛

新增独立 `engines-host` 控制环境，只安装 SDK、必要协议/日志及轻量依赖；它不计入六个执行环境。

**不要直接清空当前 `.venv` 的推理依赖**：`kernel_boot.json` 中 pipelines、task、scheduler、media、publishers、daemons 都还用同一解释器。先将 engines 切到独立 host，再按各域实际需要分别梳理共享 `.venv`。启动配置的变更需与对应维护会话协同。

建议声明关系为 `引擎 → profile → 完整依赖锁 → 解释器`。一个 profile 多个引擎；同版本包允许 uv 缓存/硬链接复用，但只在同文件系统等条件满足时成立，不承诺“额外环境磁盘零成本”。模型权重继续统一在 `/home/Architecture/checkpoints`，不在各 venv 复制权重。

## 8. 实施和验收顺序

1. 固化 AST 引擎/工具清单、ENV 映射、每组完整依赖锁及系统程序版本；清掉未使用声明，禁止 Git main 和依赖 override 掩盖冲突。
2. 先实现干净 worker 生命周期、文件引用传输与工具分派；建立主进程禁止导入执行库的验收条件。
3. 分组新建候选环境，不覆盖当前可用环境。依赖解析及基础 import 先行；随后才是模型加载与真实推理。
4. UI-TARS 必须继续使用同一版本官方 Prompt/动作格式/解析器；固定截图真实输出解析通过后再接 Node 执行器。它不能用“合并后 import 成功”替代真实验收。
5. 每次 GPU 加载前先探测显存及已有进程；用真实样本验证各模型产物、性能、取消、OOM、完整释放，以及多引擎组合调用。
6. 五组候选只有真实验收不退步才合并；否则保留六组或按证据拆分。数量服从模型完整能力，不局部禁用功能凑数量。
7. 全部处理器、工具、组合步骤及异常路径确认隔离后再切换 engines host；后续清理旧环境需另行明确授权。

## 9. 本轮证据与限制

调查原始材料在变体 `tmp/engine-env-audit/`：

- `engines.json`：34 个类的 AST 声明与导入清单。
- `installed-metadata.json` / `metadata-conflicts.json`：实际安装版本及基础约束检查。
- `host-manifest-drift.json`：总清单与主环境差异。
- `upstream-pypi.json`：从官方 PyPI 查询的指定版本元数据。
- `candidate-classic.in` / `.resolved.txt` / `.resolve.log`：六组方案中共享 HF4 包集解析，152 包。
- `candidate-hf4-unified.in` / `.resolved.txt` / `.resolve.log`：五组候选中合并 HF4+speech 的包集解析，251 包。

解析采用 `uv pip compile --no-config --python-version 3.11`、官方 PyPI；不使用 override、`--no-deps`，不安装进现有 venv。首次禁止 source build 的解析因 openai-whisper 只有 sdist 无法生成元数据；随后允许临时隔离元数据构建后成功，这个初始失败不是包版本不兼容。

以上两个解析结果是调查产物，**不是可直接部署的最终锁**：尚未纳入项目 bootstrap 包、十个 spaCy 模型、完整系统依赖、精确 CUDA wheel 来源及所有模型实测。HF5 与 FLUX/Paddle 的建议也未完成新组合真实加载，不能称六组已全部通过验收。

官方依据：

- Nunchaku v1.0.1 项目依赖：<https://github.com/nunchaku-tech/nunchaku/blob/v1.0.1/pyproject.toml>。
- Nunchaku v1.0.1 扩展构建按 Torch 主次版本标记 wheel：<https://github.com/nunchaku-tech/nunchaku/blob/v1.0.1/setup.py>。
- WhisperX 当前 main 项目依赖（浮动来源，仅用于揭示总清单问题）：<https://github.com/m-bain/whisperX/blob/main/pyproject.toml>。
- ClearVoice 0.1.2：<https://pypi.org/pypi/clearvoice/0.1.2/json>。
- NeMo 3.0.0：<https://pypi.org/pypi/nemo_toolkit/3.0.0/json>。
- wtpsplit 2.2.1：<https://pypi.org/pypi/wtpsplit/2.2.1/json>。
