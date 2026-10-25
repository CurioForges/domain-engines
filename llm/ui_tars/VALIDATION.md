# UI-TARS-1.5 基础引擎验证记录

2026-10-23，`/home/Architecture/atelier-reel-solo-kernel`。

## 已通过的真实验证

- 固定权重 `ByteDance-Seed/UI-TARS-1.5-7B@683d002dd99d8f95104d31e70391a39348857f4e`。
  七个 FP32 safetensors 分片共约 33.17 GB，逐文件哈希核对；权重位于共享
  `/home/Architecture/checkpoints/hf_cache/models--ByteDance-Seed--UI-TARS-1.5-7B/`。
- 使用六环境方案中的 `hf4-media`：Torch 2.5.1、Transformers 4.52.4、ui-tars 0.1.4。
- Prompt、动作格式、解析器统一使用官方提交
  `d9dedaf620a2f5776b26f944268f180ef08c6b82`；模板和解析器在运行时校验 SHA-256。
- 同一官方提交的固定截图 `data/test_messages.json[-1].content[0]`，1920×1080；
  SHA-256 `6a7ca9db218a0b16e95cfed8380535e7e7392a15a9616d298aa244ea9b0d9c93`。
- 加载前实际空闲显存 GPU0/1 为 16043/15979 MiB；双卡 bf16 加载耗时约 23.4 秒。
- 真实任务：`Click Color Management in the Preferences sidebar.`。
- 模型原始输出动作：`Action: click(start_box='(185,541)')`。
- 同版本官方解析器解析成功，原样返回 `parsedPredictions`，未混入 TS 版坐标字段。
  换算原图像素约 `(183.85, 535.05)`，命中预期区域 `[100,530,298,557]`。
- 推理耗时约 13.4 秒；进程退出后显存恢复到 16043/15979 MiB。

## 范围

已完成真实模型加载、固定截图推理、官方动作解析、预期落点核验及释放。
该结果只证明此固定样本与基础契约；不等于发布业务步骤、桌面执行或账号状态恢复已验收。
本次引擎只返回动作，没有执行点击，也没有接入 Node 执行器。

## 证据

变体 `tmp/engine-env-migration/uitars-real.json` 包含显存、任务、模型原文、解析结构和命中结果；
同目录 `uitars-real.jsonl` 包含完整加载/推理日志。
原始截图、模板及哈希探查保留在 `tmp/uitars/`。

轻量宿主通过独立文件描述符 JSON 协议调用干净工作进程，模型/图像库不导入宿主。
环境、其他引擎加载结果及实际启动验收另见 `docs/EXECUTION_ENVIRONMENTS.md`。
