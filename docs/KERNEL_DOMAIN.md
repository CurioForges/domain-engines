# engines 域与设置

引擎库保持纯计算；设置字段由本域的 EngineSettings 与 IngestConfig 声明。engines 进程启动时把字段描述和旧表中的现存值发送到 web.settings_register。Web 域在自己的 web_settings_catalog / web_settings_values 分类中保存定义和配置值，并在注册响应中返回各设置区的逻辑存储位置。engines 在每次需要配置时通过内核存储枢纽直接读取 Web 域的设置记录；修改仍通过 web.settings_update 由 Web 校验并写入。term_cloud_api_key、采集 Cookie 等密钥只在内核跨域存储查询中供所属域使用，Web HTTP 设置列表只返回是否已配置。

旧 engines_settings 与 engines_ingest_settings 分类仅供首次注册迁移；运行时不再从中读取或写入。采集配置仍由 engines.configure_ingest 校验 IngestConfig，拒绝 Python 回调和不可执行的 Node 路径。


系统设置的 engines/general 区注册 `huggingface_token`（界面标签 HUGGINGFACE_TOKEN，密钥字段）和 `models_dir`（模型权重目录）。每次模型、媒体工具或来源探测调用读取一次设置快照，传入本次工作进程；保存后下一次调用生效，不修改正在运行的进程，也不搬移已有权重。

非空 Token 在子进程启动前同时映射为 HUGGINGFACE_TOKEN 与 HF_TOKEN，以覆盖旧 pyannote 调用和标准 Hugging Face Hub 客户端。模型目录映射为 GCP_MODELS_DIR，相对路径基于变体根目录解析。设置为空时沿用启动环境中的 GCP_MODELS_DIR，模型目录最终缺省为 checkpoints。独立进程启动前将 HF_HOME、HF_HUB_CACHE、HUGGINGFACE_HUB_CACHE、TRANSFORMERS_CACHE、PYANNOTE_CACHE 统一到该目录的 hf_cache，覆盖继承的缓存路径，确保库首次导入即读取正确位置；HF_ASSETS_CACHE、HF_XET_CACHE、HF_MODULES_CACHE 分别在 hf_cache 的 assets、xet、modules 下，Torch、NeMo 与 Paddle 缓存分别通过 TORCH_HOME、NEMO_CACHE_DIR、PADDLE_PDX_CACHE_HOME 定位到模型根目录的 torch_cache、nemo_cache、paddlex 下。NeMo NGC 下载不读取 TORCH_HOME，必须单独设置 NEMO_CACHE_DIR。已有用户目录缓存不自动搬移。宿主不修改全局环境变量，不把 Token 写入调用审计、日志或诊断返回值；工作进程诊断只返回令牌是否配置。

系统设置 `engines/general.ollama_host`（LLM 服务地址）与 `ollama_token`（LLM Token，密钥字段）保留原字段名，已有配置无需迁移。Token 默认空，不从环境复制到字段定义；每次调用读取设置快照，通过公共 worker_environment 在工作进程启动前映射为 OLLAMA_API_KEY。设置非空优先，留空沿用启动环境 OLLAMA_API_KEY。两种 SDK 均发送 Authorization: Bearer，密钥不混入通用 LLM 设置 JSON，不进入审计或诊断响应。修改后下一次调用生效。

聊天、视觉、翻译、组合 LLM 与向量引擎统一使用 `llm/client.py` 的 LLMClient。仅 localhost、回环 IP（包括 127.0.0.1、[::1]）且路径未以 /v1 结尾时，携带令牌查询 /api/tags，验证原生模型列表结构后使用 Ollama SDK。探测不跟随重定向，避免远端获得本机卸载权限。404/405 或非原生响应结构转 OpenAI；401/403、超时、5xx 或重定向直接失败，不切协议。局域网及远程地址不探测 Ollama，始终用 OpenAI SDK；显式 /v1（允许尾斜线）始终用 OpenAI，其他兼容地址自动补 /v1，保留网关路径前缀。

只有已确认的本机原生 Ollama 执行模型列表检查、预热与 keep_alive=0 卸载并等待 ps 状态；OpenAI 模式只关闭客户端连接，不调用原生端点、不发预热请求，也不要求模型别名出现在 /models。聊天输出统一为文本/文本迭代器，视觉 images 转 OpenAI image_url 内容块，向量按返回 index 恢复输入顺序并由引擎保留原 L2 归一化。num_predict 映射为 OpenAI max_tokens，temperature/top_p 按标准参数传递；num_ctx、think 属原生专用参数，不发送到兼容接口。原生重试与 thinking 降级集中在客户端层，兼容模式沿用 OpenAI SDK 的重试。

## 未保存的 LLM 表单探测

`engines.probe_llm` 接收 Ephemeral 消息，data 直接包含 `host`、`token`、`model`，可选 `capability`（chat 默认、embedding）与 `mode`（inference 默认、models）。例如：

```json
{"host":"http://debian.lan:8056/v1","token":"用户本次输入的令牌","model":"auto","capability":"chat","mode":"inference"}
```

处理器不读取已保存的 LLM 设置，不保存本次输入；token 省略或空字符串代表本次不使用凭据，不回退到系统设置或 OLLAMA_API_KEY。调用方须显式传入表单当前值。默认做一次实际最小调用（聊天上限 16 token，向量输入 test），可能产生服务端推理费用；models 模式仅查模型列表，返回 model_listed，不代表推理成功或模型别名不可用。查询能力、协议识别、HTTP 鉴权与推理复用公共 LLMClient；只在本机原生 Ollama 的实际推理探测后执行对应模型卸载，模型列表探测不卸载任何模型。探测请求超时为 15 秒，无瞬态自动重试。

回执包含 ok、protocol、endpoint、model、capability、mode、inference_tested、elapsed_ms；向量成功时额外返回 embedding_dimensions；models 模式返回 model_count/model_listed。失败返回 error.code/message/http_status（如果可用），区分 authentication_failed、not_found、rate_limited、timeout、connection_failed、invalid_configuration_or_response、upstream_error。不回显 Token、完整上游异常正文、模型生成文本或向量内容。参数校验失败直接拒绝，不回显输入。执行复用引擎域串行队列与取消机制，不创建任务，也不自动重试已有任务。

ModelScope 下载缓存由 MODELSCOPE_CACHE 统一定位到模型权重根目录的 modelscope/hub。当前 SDK 的会话/凭据目录不读取这个环境变量，公共 initialize_model_libraries() 在工作进程导入模型之前设置 ModelScopeConfig.path_credential 到同根目录的 modelscope/credentials。BaseModel 加载入口也复用该初始化，覆盖 map_concurrent 等二级 multiprocessing 子进程；不安装 ModelScope 的 profile 跳过该 SDK 初始化。会话文件及未来显式登录写入的凭据都留在此目录，不更改系统 HOME/USERPROFILE 或第三方安装文件，不搬移旧用户目录凭据。
