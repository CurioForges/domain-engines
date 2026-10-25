# UI-TARS 原生引擎

消息入口 `engines.UITarsEngine`，继承 BaseModel，GPU 重引擎，共享执行 ENV `hf4-media`。
模型固定为 ByteDance-Seed/UI-TARS-1.5-7B，revision
`683d002dd99d8f95104d31e70391a39348857f4e`。

通过 `models_dir()/hf_cache` 下载 HF snapshot，不写用户 HOME、不复制一套权重。
当前变体 kernel_boot.json 指定 GCP_MODELS_DIR=/home/Architecture/checkpoints/。
本地权重优先；缺失时下载固定 revision。发布文件约 33.17 GB（FP32），按官方模型配置
以 bf16 加载时参数约 16.58 GB，不静默量化或 CPU 卸载。
实际加载前检查所选 GPU 的可用显存；每卡预留 1.5 GiB，再为整模型预留 1 GiB，
剩余容量不足以装入 meta 模型按目标精度计算的参数与缓冲区则显式失败。
这只是加载前资源闸门，不能保证任意图片或生成长度都不会 OOM。

输入沿用引擎域通用信封：

```json
{
  "init": {"device_ids": [0, 1]},
  "kwargs": {
    "instruction": "将标题输入框设置为本次任务标题",
    "screenshot": "/absolute/path/screenshot.png",
    "history": [],
    "scale_factor": 1,
    "max_new_tokens": 512
  }
}
```

`device_ids` 可省略，省略时使用 BaseModel 选出的单卡；多卡必须显式指定。
`history` 最多 5 项，每项为 `{screenshot: 路径, prediction: 上一次模型原文}`。
历史由调用者传入，模型实例不保存任务、账号或页面会话。
截图须为执行器实际抓取的截图；`scale_factor` 为截图像素到执行器坐标的倍率。

跨域调用可使用 `kwargs.screenshot_base64` 传入原始 PNG/JPEG 图像的 base64，
与 `screenshot` 文件路径互斥；每张解码后的图片最多 2 MiB，像素数不超过
MAX_PIXELS。history 中的图像同样支持二选一。发布域采用图像数据调用，
引擎不读取另一业务域的文件。已有域内固定样本验证仍可使用文件路径输入。

输出为纯 JSON：`model`、`revision`、`prediction`、`parsedPredictions`、`screenContext`。
Prompt、动作格式、解析器统一固定在官方提交
`d9dedaf620a2f5776b26f944268f180ef08c6b82` 的 UI-TARS-1.5 契约。
原样提取该提交 `data/test_messages.json[0].content` 的模板，只替换任务正文。
模板版权为 Copyright (c) 2025 Bytedance Ltd. and/or its affiliates，Apache-2.0，
许可全文见 `LICENSE`。
保留该模板的 box token 动作格式；历史动作沿用同一提交部署文档的 add_box_token 处理。
来源与哈希见 `contract.json`；推理和解析前校验模板及解析器文件哈希。
`ui-tars==0.1.4` 的解析器文件与该提交 `codes/ui_tars/action_parser.py` 逐字节一致。
调用其 `parse_action_to_structure_output`，
按 qwen25vl 模式解析；图片 processor 和解析器共享相同 min/max_pixels。
`parsedPredictions` 原样保留官方 Python 解析结果（包括归一化坐标字符串
`start_box/end_box`、`thought`、`reflection`、`action_type`、`action_inputs`、`text`）。
不混入 Desktop TypeScript 解析器的 start_coords/end_coords 字段。
调用方后续按截图尺寸和 scale_factor 将框中心换算到执行器坐标。

每次允许有序白名单动作序列（1–64 项），逐项校验后原样返回：click、left_double、right_single、drag、hotkey、type、
scroll、wait、finished。校验每项坐标、参数和动作数量；某项非法时整批显式失败。
`finished` 只代表模型提出完成，业务步骤是否成功仍由调用方后验验证。
本引擎只推理与解析，不执行动作、不生成/执行 PyAutoGUI 代码、不持久化发布缓存。
在固定截图真实推理及解析通过前，不接入 Node 执行器。

官方资料：
- https://huggingface.co/ByteDance-Seed/UI-TARS-1.5-7B
- https://github.com/bytedance/UI-TARS/blob/main/README.md
- https://github.com/bytedance/UI-TARS/blob/main/codes/ui_tars/action_parser.py

实现、官方模板、契约来源、许可、依赖和验证记录均位于本目录。
运行环境由environments/requirements-hf4-media.txt 的完整精确依赖统一构建；本目录不再维护重复依赖清单。
验证状态见 [VALIDATION.md](VALIDATION.md)。
