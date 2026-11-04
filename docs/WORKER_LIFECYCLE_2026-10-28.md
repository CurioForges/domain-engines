# Worker 生命周期与终态等待修正（2026-10-28）

## 职责及统一入口

- `execution/worker_client.py`：独立解释器启动、socket 命令、Worker 存活、释放确认与进程退出。正常加载和推理无固定总时限。
- `execution/windows_job.py`：保留实际解释器进程句柄，避免仅观察 venv redirector；观察真实退出码，Job Object 回收后等待解释器退出并关闭句柄。
- `execution/cancellation.py`：同一取消标记连接异步排队与同步 Worker；异步竞争锁和取消事件，无业务 API 轮询。
- `control/domain.py::_run_worker`：通用引擎与媒体工具共用线程取消/进程回收等待。真实 Worker 未停止前不释放执行槽。
- `control/domain.py::_execution_stage`：统一生成调用阶段快照、临时 progress 及 `engines.execution` 内核遥测，不再额外包装 Worker 起止日志。模型调用阶段持久化到已有调用审计；工具调用通过当前执行快照和遥测观察，不新增第二套消息账本。持久生命周期仍由实际加载、推理、下载及批量执行的责任模块产生配对起止日志。
- Python/Node SDK：提供可取消、可被断连/失败回执结束的无执行总时限等待；Kernel 原有消息生命周期和域退出失败回执不变，无新增 Rust 状态或轮询接口。

## 四项修正

1. finish 必须取得释放确认且实际进程正常退出；提前退出即使返回码0也不能冒充完整收口。未完成请求不能静默成功，正常 finish 可重复调用。
2. socket 暂无数据时同时检查实际进程是否退出；已有结果帧优先读取，最终释放仍检查退出码。
3. 阶段包含排队、环境准备、Worker启动、加载、推理/工具/批次、释放确认、已回收以及 succeeded/failed/cancelled；关联 call_id、message_id、logical_id、Worker PID和阶段时间。嵌套 Worker 上报通过本域 worker_context 中继，不跨业务域导入。阶段不是伪造心跳，不推断CPU/GPU活动就是有效进展。
4. 排队取消立即结束本次排队，不释放前一个任务持有的锁；取消与取得锁同时发生也会正确归还自己的锁。运行中取消继续持有执行槽，直到线程和进程树清理完成。

## 等待契约与调用方

- Node：`request(..., {timeout: null, signal})`；Python：`request(..., timeout=None)` / `wait_result(..., timeout=None)`。
- request 的发送接收确认仍有30秒上限；执行等待到最终回执、用户取消或连接断开。有限 timeout 仍可显式使用，默认行为不变。
- Python 修复接收确认完成和用户取消同时发生时 wait_for 可能吞掉取消的竞态。
- 发布域视觉调用及媒体探测改用无执行总时限等待，移除视觉180秒和整任务1800秒自动取消及其设置项。登录等待、浏览器操作、上传停滞等具体操作限制保留。
- pipelines 两个统一 call_engine 入口默认 timeout=None，外部同步 Future 也不再隐含加3600秒上限；保留原取消消息和终态结果释放逻辑。
- 取消本地 SDK 等待本身不代表远端任务取消；业务调用方仍使用 engines.cancel。域内审计使用 cancelled，Kernel 四阶段协议中取消通过既有失败终态收口。

## 验证和边界

- Worker生命周期：13项，含真实Windows CPU Worker正常释放、异常终止、无socket EOF时死亡、释放失败不得成功、锁竞态、排队取消、运行中取消等待真实清理。
- Python/Node终态等待：各5项（中间回执持续等待、有限超时兼容、用户取消、连接断开、失败回执）。
- 既有双SDK消息ID、延迟结果和多等待者回归通过；Windows须使用实际Python解释器运行旧fixture，venv redirector继承管道会导致旧fixture EOF等待不结束。
- 管线执行/检查点/无总时限引擎等待：21项。
- 发布域相关回归：28项，视觉调用等待选项与取消关联另有9项相关用例复验。
- 隔离真实Kernel联调：Node调用实际引擎控制器及真实CPU Worker；排队取消及时失败且不释放别人的锁；Worker崩溃和整个引擎域异常退出均返回失败；收到结构化阶段遥测。记录在 `tmp/lifecycle-kernel-foN9Xl/result.json`。
- 没有GPU/UI-TARS真实推理或真实平台发布验收。

## v0.1.15 交付状态

- 官方版本已发布：https://github.com/NomadAnget/Atelier-Kernel/releases/tag/v0.1.15 。版本提交 e013a7580919fa9b7d92520a7cda2a5c0cb35531，保留 v0.1.14 及后续 SDK 修正。
- 发布工作流 40681656493 全部通过，包含 Linux、Windows、macOS CI、运行时构建及 SDK 打包：https://github.com/NomadAnget/Atelier-Kernel/actions/runs/40681656493 。
- 本机正式发布产物已核对 SHA256 并安装；Kernel、Python SDK、Web SDK、Publishers SDK 均为 0.1.15。业务空闲后已完整重启，8645 恢复、七个域 active，相关主进程已重新加载。
- 升级后 Worker 13 项、发布域基础回归 9 项、Python 补充回归 35 项通过；Web 构建通过。Web 全量测试未通过，已发现 Windows URL pathname 生成 /G:/ 路径以及部分旧断言问题，不计为全量验收通过。
- 升级前文件及数据库备份、官方产物和验证日志位于 tmp/kernel-v0.1.15/。业务仓库修改保留本地，未提交或推送；未触发 GPU 推理或真实平台发布。
