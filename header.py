"""engines 域窗口 —— 处理引擎(纯计算件)。

契约:引擎=输入→输出,**禁的是消息与持久化副作用**(不碰存储、不自行发事件),
由调用方(scheduler / pipelines / daemons)代为发布相关事件。
**日志不在禁列**:日志门面(`atelier_runtime.logger`)对全系统开放——毫秒级纯计算核按惯例沉默
(可见性由调用方日志负责),分钟级执行体(GPU 推理)必须按引擎基类规矩
打生命周期日志(加载/心跳/耗时,layer=ENGINES)。

2026-11-04:旧内核纪律元数据(`PUBLISHES` / `SUBSCRIBES` / `VENDORED` /
`FRAMEWORK_HELPERS` / `STATE_ALLOWED` / `PUBLIC`)已删除——内核 `--check`(M1–M7)
不读取它们,域代码也从未引用;跨域导入与 IPC 描述符由内核检查器静态执法。
"""

from __future__ import annotations

DOMAIN = "engines"
