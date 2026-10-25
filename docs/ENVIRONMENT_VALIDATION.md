# 六个共享执行环境实施与验证

日期：2026-10-23；变体：`/home/Architecture/atelier-reel-solo-kernel`。

## 结论

- 已实施一个轻量宿主 `engines-host` 和六个共享执行 profile。旧 `.venv`、旧子环境与权重保留作回退，没有删除。
- 34 个引擎声明逐项完成实际加载/释放：29 个模型、服务或浏览器入口加载成功，5 个组合控制器就绪。组合器初始化与底层模型推理分别记录。
- 六环境与宿主的 `uv pip check` 均通过；六个执行环境的完整依赖锁已合并到对应 `environments/requirements-<profile>.txt`；基础环境使用项目根 `requirements-base.txt`。
- 宿主只通过 JSON/文件引用调度干净执行进程。模型、图像、音频库的导入与大对象编解码均在执行环境中。
- 本地 8790 已切至轻量宿主；真实 SDK/内核链路已验证 OCR 批次与 UI-TARS。

## 实际依赖版本

| 环境 | 包数 | Torch | Transformers | NumPy | 主要组件 |
|---|---:|---|---|---|---|
| `engines-host` | 12 | — | — | — | SDK 0.1.12；不含推理/媒体库 |
| `hf4-media` | 172 | 2.5.1 | 4.52.4 | 1.26.4 | ClearVoice 0.1.2；Whisper；spaCy；UI-TARS；媒体工具 |
| `speech` | 191 | 2.6.0 | 4.52.4 | 1.26.4 | NeMo 3.0；pyannote 3.1.1；SpeechBrain 1.1.1 |
| `indextts` | 152 | 2.8.0+cu128 | 4.52.1 | 2.2.6 | 上游完整锁；Torch cu128 |
| `hf5-media` | 89 | 2.6.0 | 5.18.0 | 1.26.4 | 固定 Diffusers 0377f0c；PEFT 0.21 |
| `flux-nunchaku` | 60 | 2.5.1 | 4.55.4 | 1.26.4 | Nunchaku 1.0.1+torch2.5；Diffusers 0.35.1 |
| `paddle-ocr` | 91 | — | — | 2.3.5 | Paddle GPU 3.2.2 cu126；PaddleOCR/PaddleX 3.7 |

## 逐项加载结果

以下为修复后的最终整批复测。每项经真实环境 Python 创建新进程、实际执行 `_load_impl` 后释放并等待退出。

| 引擎 | 环境 | 设备 | 类型 | 总耗时（秒） |
|---|---|---|---|---:|
| `CuratorEngine` | `hf4-media` | `cuda:0` | 组合控制器就绪 | 1.66 |
| `DirectorEngine` | `hf4-media` | `cuda:0` | 组合控制器就绪 | 1.65 |
| `SentenceSegmentEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 11.09 |
| `SplitPredictorEngine` | `hf4-media` | `cpu` | 实际模型/服务/浏览器加载 | 2.81 |
| `UITarsEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 24.07 |
| `CoverEngine` | `hf4-media` | `cuda:0` | 组合控制器就绪 | 1.67 |
| `FireRedDiffuseEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 33.94 |
| `QwenImageTextEncodeEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 22.27 |
| `DemucsEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 3.26 |
| `IndexTTSEngine` | `indextts` | `cuda:0` | 实际模型/服务/浏览器加载 | 26.18 |
| `LangIdEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 12.64 |
| `Nemotron3DiarizationEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 5.50 |
| `OverlapDetectEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 10.33 |
| `PaddleOCREngine` | `paddle-ocr` | `cpu` | 实际模型/服务/浏览器加载 | 4.05 |
| `QwenImage21DecodeEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 5.48 |
| `QwenImage21DenoiseEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 28.25 |
| `ImageGenEngine` | `hf5-media` | `cuda:0` | 组合控制器就绪 | 1.84 |
| `QwenImage21TextEncodeEngine` | `hf5-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 18.75 |
| `RapidOCREngine` | `hf4-media` | `cpu` | 实际模型/服务/浏览器加载 | 2.32 |
| `RifeEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 1.99 |
| `SingingDetectEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 4.28 |
| `SlideEngine` | `hf4-media` | `cpu` | 实际模型/服务/浏览器加载 | 1.95 |
| `SpeakerEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 8.12 |
| `SpeakerEmbeddingEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 9.66 |
| `SpeechSegmentEngine` | `speech` | `cuda:0` | 实际模型/服务/浏览器加载 | 6.33 |
| `SpeechSeparationEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 6.59 |
| `TextEraseEngine` | `flux-nunchaku` | `cuda:0` | 实际模型/服务/浏览器加载 | 26.40 |
| `SileroVadEngine` | `hf4-media` | `cpu` | 实际模型/服务/浏览器加载 | 1.65 |
| `WhisperEngine` | `hf4-media` | `cuda:0` | 实际模型/服务/浏览器加载 | 20.49 |
| `NewsCollectEngine` | `hf4-media` | `cpu` | 组合控制器就绪 | 1.84 |
| `EmbeddingEngine` | `hf4-media` | `ollama` | 实际模型/服务/浏览器加载 | 7.42 |
| `LLMBaseEngine` | `hf4-media` | `ollama` | 实际模型/服务/浏览器加载 | 10.95 |
| `LLMGeneralEngine` | `hf4-media` | `ollama` | 实际模型/服务/浏览器加载 | 43.05 |
| `TranslationEngine` | `hf4-media` | `ollama` | 实际模型/服务/浏览器加载 | 18.35 |

加载前后显存及实际解释器完整记录：`tmp/engine-env-migration/load-final.json`。

## 真实推理与隔离链

- **UI-TARS**：固定同版官方截图和任务，双卡 bf16 实际加载及推理；官方 Prompt、模型 revision、解析器契约保持同版。原始动作 `click(start_box='(185,541)')` 解析成功，原图落点约 `(183.85,535.05)`，命中 `[100,530,298,557]`。退出后显存恢复。详见引擎目录 `llm/ui_tars/VALIDATION.md`。
- **Qwen 图像组合器**：真实三阶段编码→去噪→解码，产出 PNG；模型中间张量经执行进程内的文件引用编解码，不将 Tensor 送入宿主。测试为384分辨率/单步，用于链路验证，不作画质验收；模型默认采样参数未缩减。
- **PaddleOCR CPU/GPU**：两条真实推理路径均返回96个文本区域，包含 Color Management。CPU 默认开启 oneDNN，不再强制关闭。
- **FLUX/Nunchaku**：512×512测试图，原8步真实CUDA推理成功并返回图像文件引用，退出后显存恢复；不是仅导入二进制扩展。
- **跨环境组合**：HF4调用Paddle返回实际OCR结果；HF4调用HF5的FireRed条件编码器，bf16张量经文件引用恢复为CPU张量，形状 `[1,215,3584]`、值有限，调用方仍为Torch2.5.1。
- **CPU 批量进程池**：两项真实 RapidOCR 推理，同序返回65/65个条目，进度1/2、2/2。
- **宿主启动与工具**：完整 settings 注册/boot、语言查询、图片转换及 NumPy 文件引用音频分析之后，`sys.modules` 中 Torch、NumPy、PIL、OpenCV、Transformers、Diffusers、Paddle、Ollama、yt-dlp 均未导入。
- **取消/失败回收**：普通取消、失败帧、嵌套模型加载取消均完成进程回收；嵌套取消约6.62秒，没有存活进程组成员，GPU空闲显存恢复至16043/15979 MiB。

## 真实 8790 / 内核验收

- 最终宿主 PID `637976`，启动命令 `./.venvs/engines-host/bin/python`，`engines.ping` ready=true、34个引擎、active_calls=0。
- 经 `/api/handler-call` → 官方 Node SDK → Kernel → engines → 目标执行环境完成真实 OCR 两项批次和 UI-TARS 推理。
- UI-TARS 超过调试接口单次30秒等待，首次 HTTP 等待返回504；继续查询原 message_id 得到 Completed，没有重复提交。该超时不等于模型执行失败。
- 调用结束后检查真实宿主 `/proc/PID/maps`，没有 Torch、NumPy、PIL、OpenCV、Paddle 原生库。
- 最终单域重启时其他7域PID未变；没有整内核重启。装配切换由 Kernel owner 完成；为使用原生 supervisor.update，Web owner 曾补齐并本地更新控制入口。
- 首次轻量启动暴露 schema→llm_base→Ollama 导入，已回退、拆出纯标准库 llm_config，随后真实启动与设置注册成功。

## 修复记录

1. **环境解析**：调查候选锁未包含 bootstrap；正式构建时与 atelier-core 的 Pydantic 钉版一并解析，未使用 override 或 --no-deps。
2. **SDK版本**：宿主明确使用当前0.1.12 wheel，不取目录中的旧SDK。
3. **Slide**：补齐匹配 Playwright 的官方 Chromium，资产归变体 data/engine-browser-assets；新构建流程包含浏览器资产。
4. **Speaker**：复用精确类型许可 `loading_context`；不关闭 Torch weights_only。
5. **ClearVoice**：原失效资源链接指向 /mnt/wsl/checkpoints；原子修复为 /home/Architecture/checkpoints，未复制或删除权重。算法分块/声道对齐修复保留。
6. **Paddle**：3.3.1在真实推理仍触发PIR/oneDNN错误。按[官方维护者建议](https://github.com/PaddlePaddle/PaddleOCR/issues/18162)采用3.2.2 GPU运行时，保留OCR3.7、PP-OCRv6、CPU oneDNN和GPU能力，并实际验证；不通过禁用加速掩盖问题。
7. **组合调用**：同环境与跨环境子引擎均用干净进程及文件引用；嵌套进程继承所属根工作进程组，取消可覆盖整个模型进程树。
8. **并发**：保留原多卡进程池；CPU引擎无device_id构造参数时正确处理；跨卡模型禁止按卡复制多个实例，使用顺序batch。

## 最终服务状态

- 刷新最终目录元数据后，当前宿主PID `644909`，命令 `./.venvs/engines-host/bin/python`。
- ready=true、active_calls=0；目录34项、六个执行profile；其他7域PID保持不变。
- 宿主原生推理库映射为空，模型工作进程已退出；GPU空闲显存见 `final-health.json`。

## 边界

- 本次覆盖环境安装、全部引擎加载、选定真实推理、宿主隔离和原生消息链；不宣称所有模型的全部推理参数、全部发布平台或完整业务管线均已验收。
- RIFE的资源不足线性插帧分支、GGUF/LoRA模型选型等原算法策略未当作依赖补丁删除；显存不足会在加载前检查并显式报告。
- 已保留旧环境及首次失败证据；本轮没有提交、推送或恢复生产任务。生产任务由用户暂停。

## 证据目录

变体 `tmp/engine-env-migration/`：`final-environments.json`、`load-final.json`、`host-isolation.json`、`native-runtime.json`、`uitars-real.json`、`imagegen-real.json`、`paddle-real.json`、`paddle-gpu.json`、`cpu-batch.json`、`cancel-probe.json`、`cancel-nested.json`、`cross-profile.json`、`flux-real.json`、`final-health.json`、`kernel-check.log`。

首次与修复复测分别保留在 `load-all.json`、`load-repaired.json`，不覆盖错误证据。
