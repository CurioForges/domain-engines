# FaraEngine

`engines.FaraEngine` 使用 `microsoft/Fara1.5-4B@776a33ae5b2ad503796a97ae20fdc66f61d2feea`。
使用 `fara` 独立环境（Python 3.11.15、PyTorch 2.11、Transformers 5.18）、BaseModel Worker 生命周期与本地优先权重加载器；首次调用自动构建锁定环境并下载缺失权重到引擎设置指定的模型目录。模型在可用 GPU 上使用原生均衡分片。

输入为 `instruction`、`screenshot`（C4 对象，历史帧同型） / `screenshot_base64`、`history`、`scale_factor`。
历史保留每轮截图、原始模型输出、当时任务及实际执行反馈。

模型使用微软官方 `computer_use` 工具 JSON 协议，输出 `<tool_call>` 块。
`protocol.json` 从官方 `_prompts.py` 提取，保留工具定义和原生系统提示词，身份中的参数规格按 4B 模型卡调整。
来源地址及内容 SHA-256 记录在该文件中，许可证见 LICENSE。

返回值保留原始 `prediction` 和 `nativeToolCalls`。
`parsedPredictions` 适配现有截图动作契约，坐标按官方 1000×1000 空间归一化；滚轮正值向上。
发布域仍使用原有六阶段、数据对象绑定、原子执行和控件缓存；模型原始历史不改写为其他引擎语法。

原生 `ask_user_question` 进入现有人工处理状态；`terminate` 表示本次模型任务结束。
本引擎只推理和解析，浏览器交互、文件选择、实际输入及执行回执由发布域负责。
