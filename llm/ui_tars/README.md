# UI-TARS 原生引擎

消息入口 `engines.UITarsEngine`，继承 BaseModel，GPU 重引擎，共享执行 ENV `hf4-media`。
模型固定为 ByteDance-Seed/UI-TARS-1.5-7B，revision
`683d002dd99d8f95104d31e70391a39348857f4e`。

通过 `models_dir()/hf_cache` 下载 HF snapshot，不写用户 HOME、不复制一套权重。
当前变体 kernel_boot.json 指定 GCP_MODELS_DIR=/home/Architecture/checkpoints/。
本地权重优先；缺失时下载固定 revision。发布文件约 33.17 GB（FP32），按官方模型配置
以 bf16 加载时参数约 16.58 GB，不静默量化或 CPU 卸载。
`UITarsEngine`仅编排，两个阶段分别是继承BaseModel的`UITarsVisionEngine`与`UITarsLanguageEngine`，
通过已有独立工作进程和CPU张量文件契约传递结果，沿用图片生成引擎的顺序`with`生命周期。
视觉阶段只读取并加载官方视觉编码器权重，
图像特征移至CPU并退出视觉子引擎、回收其进程后，才加载官方语言解码器和输出头；
历史截图逐张进行独立视觉编码，特征按原图顺序合并，保留全部历史，避免多图 SDPA 块对角掩码的整体平方显存开销。
语言阶段完成也退出子引擎并回收进程。语言阶段
使用 Accelerate `get_balanced_memory` 与 `infer_auto_device_map` 均衡分片。
语言阶段保留全部输入和 KV 缓存，词表投影仅计算自回归生成所需的最后一个位置，避免预填充创建整段历史的巨型 logits。
原始截图、图像网格、官方多模态位置编码、生成与动作解析契约保持不变。
CPU只暂存权重/阶段特征，不承担模型推理；不使用隐式CPU或磁盘推理卸载。
每卡预留1.5 GiB运行余量，语言阶段另留1 GiB总余量；视觉块和语言解码层不从内部切分。
这只是加载前资源闸门，不能保证任意图片或生成长度都不会OOM。

输入沿用引擎域通用信封：

```json
{
  "init": {},
  "kwargs": {
    "instruction": "将标题输入框设置为本次任务标题",
    "screenshot": "/absolute/path/screenshot.png",
    "history": [],
    "scale_factor": 1
  }
}
```

调用方不传GPU编号或加载策略。引擎分别在两个阶段加载前探测所有可见GPU的实时显存；
视觉编码选择空闲显存最多的卡，语言生成按可用容量均衡分配到可见GPU，单卡时使用单卡。
显存预算不足或分片无法完整放入GPU时明确失败。
均衡分片不代表逐token推理时各卡计算利用率始终相同。
`history` 完整保留执行历史，不按轮数截断。每项为 `{screenshot: 路径, prediction: 上一次模型原文}`。
历史项还可携带 `instruction`（当轮完整目标）与 `execution_feedback`（实际执行结果），按原顺序送入模型。
每轮目标、上一动作的执行反馈和本轮截图合在一个 user 消息中，与原生 assistant 动作交替，完整保留历史。
当次 `instruction` 始终放在官方模板的主任务位置；历史中的 `instruction` 标记为此前目标，作为记录保留。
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

## 自动生成预算

调用方不提供max_new_tokens。语言子引擎读取固定checkpoint的max_position_embeddings，
扣除包含截图与历史在内的实际输入token；再按各GPU分配的K/V投影头数、维度、精度和层数，
结合加载完成后的实时空闲显存计算KV容量，每卡保留1.5GiB运行余量。
最大输出取上下文剩余容量与各卡KV剩余容量的最小值，不再对外设置512/2048之类固定上限。
EOS仍会让生成提前自然结束；输入已满或显存预算不足会明确失败，达到预算但没有EOS时继续拒绝执行截断动作。
KV估算不覆盖所有瞬时激活和运行时并发占用，不能保证任意输入均不发生OOM。
