# 引擎域对齐 Kernel 0.0.9 处理器契约

## 已确认的问题

以正式 Gitea `master` 的 `2b5100f` 为基线。发布元数据已标注 Kernel/SDK 0.0.9，但 `control/domain.py` 的固定处理器和 `register(declaration)` 的动态引擎仍调用 `sdk.handler(name)(fn)`。HUR 8001 的旧引擎实例在注册阶段报 `AtelierDomain.handler() missing 1 required positional argument: 'contract'`，未进入正常就绪。Web 的设置路由已经存在，本 PR 不修改 Web。

## 变更边界

- 在 Engines 补齐控制、媒体工具、动态引擎的公开注册契约：用途、版本、已使用的消息类型、参数/输入/结果 schema 和可校验示例。以现有处理器、实际调用和公开契约为依据；不得凭空收紧请求、改变处理器名、结果、消息策略或错误语义。
- 动态引擎按各自已公开的输入输出声明注册。核对源码发现和发布 catalog 两条路径都保留足够的契约信息；生成或加载 catalog 不应导入模型依赖。不要用一份空泛 schema 掩盖不同处理器的差异。
- 沿用 Kernel、SDK 和其他域的公开契约，不修改公共基础设施，不引入旧 SDK 兼容层；不改推理、任务、设置发布和进程启动机制。

## 验收

- 对照注册清单核对固定和动态处理器覆盖，校验示例；核对现有调用方的真实载荷和结果形状，包括可选字段和已支持的消息类型。
- 用正式 Kernel/SDK 0.0.9 在隔离实例中从零域逐步 attach，确认 Engines Active，处理器目录和自描述可读；用 `engines.ping`、`engines.catalog` 做无推理验证。
- 用同一隔离实例先接 Web 再接 Engines，核对 Engines 按原流程提交设置且 Web 设置接口展示其已注册的分区，不改 Web，不触发生产任务。源码与打包 catalog 路径分别验证；未验证的环境明确记录。
- 本草稿只确定施工范围；不发布、不部署，不动正在工作的 8000/8001 实例。
