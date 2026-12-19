# UIVenusEngine

`engines.UIVenusEngine` 使用 `inclusionAI/UI-Venus-2-9B@90d6dfe13ece735f82793635b69bcc10c710e2ab`。

模型基于 Qwen3.5-9B，使用 BF16 和现有多 GPU 均衡分片。它与 Fara 共用 `llm/gui_runtime.py`，并复用已经锁定的 `fara` 依赖环境（Python 3.11.15、PyTorch 2.11、Transformers 5.18）。未修改环境清单或锁文件。首次调用由既有 Worker、环境构建和本地优先权重加载流程准备环境及下载权重，目录由引擎模型目录设置决定。

线性注意力沿用 Transformers 的原生 delta-rule 算子，按原有 chunk 顺序分组运行并传递 recurrent state，降低完整历史预填充的临时张量峰值。截图、历史和文本输入保持完整；不改变权重精度。

输入：`instruction`、`screenshot`（C4 对象，历史帧同型） / `screenshot_base64`、完整 `history`、`scale_factor`。
返回：原始 `prediction`、`nativeToolCalls`、`parsedPredictions`、`protocol`、模型版本及 `screenContext`。

`protocol.py` 保留官方浏览器 `PROMPT` 和 `parse_action`，来源提交及 SHA-256 见 `provenance.json`。原生输出格式为 `<think>…</think><action>Click(point=(x,y))</action>`，浏览器坐标按官方 1000 空间归一化。推理历史保留每轮截图、任务正文、原始输出和实际执行反馈，不沿用示例程序只保留少量历史图片的选项。

本引擎只加载、推理和解析动作。六阶段推进、浏览器操作、素材与文本数据词解析、控件绑定、原子回执、缓存和发布结果归发布域所有。原生 `CallUser` 返回既有 `MODEL_ASKED_USER`，自动化流程不等待人工回答；原生 `Finished` 结束当前模型阶段。
