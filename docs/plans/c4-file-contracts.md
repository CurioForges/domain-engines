# 引擎域业务文件契约统一为 C4

逐一盘点所有实际注册的固定、动态、通用及别名处理器，覆盖各引擎模型与媒体工具的文件入参、输出目标和返回文件引用，包括嵌套字段和批量项。业务文件参数只接受明确的 C4 引用，拒绝旧字符串物理路径，不保留双轨。文件名/格式、模型标识、URL、部署配置目录等非业务文件参数保持语义。

在引擎域 SDK 边界使用现成 C4 API 解析输入、归档产物；FFmpeg、模型和内部 worker 仍按其本地 API 使用物理路径。不得修改内核、其他域，不重复实现通用能力，不把物理路径写回公开文件字段。逐项记录现有调用方因契约收紧需要迁移的入口，仅报告、不跨域修改。

验收：盘点清单覆盖实际注册集合；契约、文档与实现一致；带 C4 引用通过、相同字段的字符串被拒、非文件字符串无回归；用真实内核做覆盖不同处理器路径的代表性集成，报告未验证的模型/平台范围。

## 公开契约

业务文件用 `{"owner":"来源域","virtual_path":"逻辑/文件名.ext"}`。同一形状用于已有文件引用和输出目标。创建产物时目标的 `owner` 为 `engines`，逻辑路径后缀可供工具推断格式，显式格式参数仍按工具原契约处理。产物写完后经 SDK 归档，回执使用 C4 对象并带 `size`、`file_type`。成功的 SDR 直通返回输入引用。压缩失败项的 `path` 是请求的目标引用，只有 `ok:true` 才表示产物已归档。采集缺少封面时返回 `cover:null`。可省略目标且会产出文件的入口在 `engines:artifacts/…` 生成引用。

动态引擎的 `args`、`kwargs`、`items[].args`、`items[].kwargs` 使用同一文件字段定义。`init.warmup_video` 在单次、批量与会话载入时均使用 C4。文件返回字段继续沿用原名称，例如 `path`、`output` 和 `tracks`。接收方通过 SDK 读对象。图像、张量及数组的 `$engine_data` 载荷保留 `version`、类型、`dtype` 和 `shape` 等编码字段，文件地址改为同级 `owner`、`virtual_path`。

`concat_videos` 使用 `clips` 有序数组，FFmpeg 文本清单由 worker 生成。采集、Demucs、SpeechSeparation、ImageGen 的业务 `output_dir` 改用各自的文件目标字段。原先省略目标的调用仍可省略。`IndexTTSEngine.output_dir` 原有单文件别名仍可用，其值为 C4 文件目标。HTTP(S) URL、内联 base64、语言、模型名称、格式、部署路径和配置字段继续使用各自的原类型。

### 示例

固定工具使用 Durable `engines.extract_audio`。

```json
{"kwargs":{"input_path":{"owner":"pipelines","virtual_path":"job42/source.mp4"},"output_path":{"owner":"engines","virtual_path":"job42/audio.wav"},"output_format":"wav"}}
```

部分失败批次使用 Durable `engines.IndexTTSEngine`。

```json
{"op":"batch","collect_errors":true,"items":[{"args":["你好",{"owner":"pipelines","virtual_path":"job42/ref.wav"}],"kwargs":{"lang":"zh","output_path":{"owner":"engines","virtual_path":"job42/tts/1.wav"}}}]}
```

批量拼接使用 Durable `engines.concat_videos`。

```json
{"kwargs":{"clips":[{"owner":"engines","virtual_path":"job42/01.mp4"},{"owner":"engines","virtual_path":"job42/02.mp4"}],"output_path":{"owner":"engines","virtual_path":"job42/combined.mp4"}}}
```

## 固定注册清单（33）

固定工具使用 `data.kwargs`，表中标注 `data.` 的两个入口直接使用 data 字段。

| 处理器 | 文件入参 → 文件回执 |
| --- | --- |
| `FfmpegTool` | `data.path` → 无。调用本域 `media_metadata` worker 操作的固定别名 |
| `probe_source` | `data.source` 支持 C4 或 HTTP(S) → `source` 保留对应类型 |
| `probe_media` | `path` → 无 |
| `extract_audio` | `input_path`、`output_path` → `path` |
| `normalize_video` | `input_path`、`output_path` → `path` |
| `detect_pauses` | `path` → 无 |
| `voice_ref_metrics` | `audio` 为内联波形或 C4 `$engine_data` → 无 |
| `score_audio_span` | `audio_path` → 无 |
| `measure_loudness` | `path` → 无 |
| `extract_audio_segment` | `source`、`output` → `path` |
| `concat_audio` | `chunks[]`、`output_path` → `path` |
| `fit_audio_duration` | `source`、`output` → `path` |
| `mix_stems` | `stems[]`、`output` → `path` |
| `extract_video_slice` | `source`、`output` → `path` |
| `concat_videos` | `clips[]`、`output_path` → `path` |
| `retime_video_batch` | `segments[].source/output` → `[].path` |
| `compress_videos` | `items[].source/output` → `[].path` |
| `mux_media` | `video_path`、`audio_path`、`output_path` → `path/output` |
| `image_tool` | `source`、`output` → `path` |
| `ingest_video` | URL、可选 `outputs.video/cover` → `video/cover` |
| `cancel` | 无 |
| `catalog` | 无 |
| `configure_ingest` | 部署 Cookie/Node 路径继续为设置字符串 |
| `consumer_ready` | 无 |
| `inspect` | 新执行记录的 `output` 与处理器回执相同 |
| `language_name` | 无 |
| `ping` | 无 |
| `pipeline_registry_update` | 无 |
| `prewarm` | 无，使用环境名 |
| `probe_llm` | 无，使用端点和模型标识 |
| `split_support` | 无 |
| `term_capabilities` | 无 |
| `translate_terms` | 无 |

## 动态注册清单（41）

| 处理器 | 文件与大对象字段 |
| --- | --- |
| `CuratorEngine` | 透传 `input_data.items[].image` → `items[].image`，C4 或 URL |
| `DemucsEngine` | `input_data`、`outputs[stem]` → 各 stem 引用 |
| `DirectorEngine` | 透传 `input_data.items[].image` → `segments[].spec.image`，C4 或 URL |
| `EmbeddingEngine` | 文本入参 → C4 NumPy |
| `FaraEngine` | `screenshot`、`history[].screenshot`，内联 `screenshot_base64` 保留 → 动作数据 |
| `FireRedDiffuseEngine` | `image`、嵌入载荷、可选 `output` → C4 图像载荷和可选 `output` |
| `H3DecodeEngine` | `state` 内部载荷、`out_path` → 视频 / 音频 / 无损末帧文件 |
| `H3DenoiseEngine` | `state`、调度器与调制表内部载荷、`workdir` → 去噪后的 state |
| `H3KeyframeEncodeEngine` | `state` 条件图 → C4 `condition_latents` |
| `H3LatentUpscaleEngine` | `latents` 内部载荷 → C4 潜变量 |
| `H3ModulationEngine` | `timesteps` 时间步 → AdaLN 调制表 |
| `H3TextEncodeEngine` | `state`、`prompt` → `prompt_embeds` / `text_token_tags` |
| `ImageGenEngine` | `images[]`、`outputs[ratio]` → C4 `images[ratio]` 载荷与 `outputs[ratio]`。多阶段，批量画幅用 `ratios` |
| `IndexTTSEngine` | `reference_audio`、可选 `emotion_audio/output_path`，`output_dir` 单文件别名 → `path` |
| `LLMBaseEngine` | 通用消息 `messages[].images[]`；C4、URL 和内联 base64 → 文本 |
| `LLMGeneralEngine` | `images[]`、`history[].images[]`；C4、URL 和内联 base64 → 文本 |
| `LangIdEngine` | `input_data` → 语言 |
| `Nemotron3DiarizationEngine` | `input_data` → 区间 |
| `NewsCollectEngine` | URL 来源 → 新闻数据与远端 URL |
| `OverlapDetectEngine` | `input_data` → 区间 |
| `PaddleOCREngine` | `image` → 识别结果 |
| `QwenImage21DecodeEngine` | `latents` 载荷、可选 `output` → C4 图像载荷和可选 `output` |
| `QwenImage21DenoiseEngine` | `images[]`、嵌入与 mask 载荷 → C4 `latents` 载荷 |
| `QwenImage21TextEncodeEngine` | `images[]` → C4 嵌入与 mask 载荷 |
| `QwenImageTextEncodeEngine` | `image` → C4 嵌入与 mask 载荷 |
| `RapidOCREngine` | `image` → 识别结果 |
| `RifeEngine` | `init.warmup_video`、`input_path/output_path` → `output` |
| `SentenceSegmentEngine` | 无 |
| `SileroVadEngine` | timestamps 的 `audio_path`；frame_probs 的内联或 C4 `wav` 载荷 → 区间或 C4 概率数组与帧步长 |
| `SingingDetectEngine` | `input_data` C4 音频或波形载荷 → 概率 |
| `SlideEngine` | `input_data.image` 支持 C4 或 URL、`output`、`outputs.video/card` → `output/card` |
| `SpeakerEmbeddingEngine` | `audio` 内联波形或 C4 波形载荷 → C4 向量或向量数组 |
| `SpeakerEngine` | `input_data` → 区间 |
| `SpeechSegmentEngine` | `input_data` C4 音频或波形载荷 → 区间 |
| `SpeechSeparationEngine` | `mixture`、`output_paths[]` → `tracks[]` |
| `SplitPredictorEngine` | 无 |
| `TextEraseEngine` | `input_data`、可选 `output` → C4 图像载荷和可选 `output` |
| `TranslationEngine` | 无 |
| `UIVenusEngine` | `screenshot`、`history[].screenshot`，内联 `screenshot_base64` 保留 → 动作数据 |
| `VideoGenEngine` | `first_frame` / `last_frame` / `references[]`，`output` 前缀 → `video` / `audio` / `last_frame` 文件 |
| `WhisperEngine` | `input_data` → 转写数据 |

`BgmEngine`、`Qwen35GuiEngine` 和 UI-TARS 辅助代码没有独立注册入口。公开处理器清单以 `EngineDomain` 的固定注册和实际发现的动态目录为准。
\nClearVoice 的混合人声采用内部 WAV 文件名，PaddleX 采用逻辑文件名的扩展名。两者读取由 C4 解出后在本次调用内准备的文件，以维持依赖的文件类型分派。[ClearVoice 文件类型分派](https://raw.githubusercontent.com/modelscope/ClearerVoice-Studio/main/clearvoice/clearvoice/dataloader/misc.py) [PaddleX 输入采样器](https://raw.githubusercontent.com/PaddlePaddle/PaddleX/release/3.7/paddlex/inference/common/batch_sampler/image_batch_sampler.py)

## 调用方迁移登记

| 代码入口 | 需要迁移的调用 |
| --- | --- |
| domain-pipelines `context.py`、`engine_values.py` | 编解码及会话/批量封装。通过 SDK 归档并读取 `$engine_data`，将 `path` 改为 C4 身份字段 |
| domain-video `orchestrator.py`、`steps/s00_ingest.py`、`s01_separation.py` | 总结和 S00/S01 的媒体探测、归一化、采集、抽音、分轨、停顿分析。核对采集、分轨的输出目标和引用消费 |
| domain-video `steps/s02_speaker_tracks.py`、`s03_asr.py`、`s04b_voice_ref.py` | 脱离本域的音频临时路径、波形/向量引用及批量条目。迁移 VAD、唱声、重叠、说话人、分段、语种、ASR、声音样本工具 |
| domain-video `steps/s05_tts.py`、`s06_alignment.py`、`s07_video.py` | TTS 参考、情绪、输出与切段、对齐；S07 将 FFmpeg 拼接清单改成 C4 `clips[]`，核对 RIFE、变速批量、片段产物和探测 |
| domain-video `steps/s08_audio.py`、`s10_mux.py`、`s11_cover.py`、`s12_publish_meta.py`、`s13_finalize.py` | 混音、响度、合流、封面与视觉图片、本地视频探测、压缩批次与返回产物。现有 C4 调用需核对工件所有者和返回值消费 |
| domain-web `src/api/task-source.mjs`、`tests/task-source.test.mjs` | 本地文件来源先归档并传 C4，消费 `source` 引用。HTTP(S) 分支继续使用 URL |
| domain-scheduler `impl/publish_service.py` | `engines.FfmpegTool` 的 `data.path` 保留 `final_video` 对象，移除字符串化 |
| domain-publishers `node/service.mjs` | `probe_media` 改传 C4 文件对象。现有 `actions.file` 返回原生路径；视觉会话的内联截图无文件契约迁移 |
| domain-daemons `impl/digest/collector.py` | `NewsCollectEngine` 当前以 URL 来源调用，无文件契约迁移 |

跨域登记来自当前可读的本地调用方源码，未修改其他仓库。迁移前生成的审计记录保留在存储中。针对受影响的引擎，公开审计省略旧推理结果，历史调用 ID 不重放旧工件。

## 验证

- 独立 Windows x86_64 Atelier Kernel 0.0.10 与 Python SDK 0.0.10。使用临时文件根、独立数据库和控制管道，核对实际注册的固定与动态处理器共 67 个，运行结束后卸载测试域并停止内核。
- 使用真实 FFmpeg 及 yt-dlp 验证固定别名、C4 本地探测、抽音、顺序音视频拼接、SDR 直通、合流的两个 C4 回执字段、PNG 导出、压缩失败项及回环 URL 探测和采集。验证归档实际长度、混合批次拒绝旧字符串路径和输出域归属。
- 使用实际服务 worker 和本地 OpenAI 协议测试端点执行视觉单次、批量、会话载入/推理/卸载和向量推理。检查历史嵌套图片、C4 结果归档与读取、调用 ID 重放、公开审计结果、模型标识与配置目录字符串。验证 RIFE 预热参数、RIFE 位置参数与 Fara 历史帧拒绝旧字符串。
- 聚焦测试 57 通过、2 跳过，另有 40 个子测试通过。相同离线依赖环境的全套对照中，迁移前为 121 通过、25 失败、7 跳过，迁移后为 126 通过、23 失败、7 跳过。迁移后的失败均在基线同名用例中复现，涉及 Torch/CUDA 依赖、环境安装、UIVenus 环境断言及 worker 测试夹具。
- 未完成实际 GPU/NVENC 成功转码、真实模型权重推理、真实远端模型/采集平台、其他 OS/架构和跨域整条业务链的验收。
