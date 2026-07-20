"""engines 域窗口 —— 处理引擎(纯计算件)。

契约:引擎=输入→输出,**禁的是消息与持久化副作用**(不上总线、不碰存储枢纽),
由调用方(task/daemons)代为发布相关事件;窗口保留为空,未来确需事件先在此声明。
**日志不在禁列**:黑匣子(logger)对全系统开放——毫秒级纯计算核按惯例沉默
(可见性由调用方日志负责),分钟级执行体(GPU 推理)必须按引擎基类规矩
打生命周期日志(加载/心跳/耗时,layer=ENGINES),移植 engines/base 时继承。
"""

from __future__ import annotations

DOMAIN = "engines"

PUBLISHES: dict = {}

# 全局引擎设置(engines_settings,见 schema.py)的编辑入口。引擎库本体无服务,
# 处理器由组装点用 core.settings 底座接线(通用 owner)——库代码仍零消息零持久化。
SUBSCRIBES: dict[str, str] = {
    "web/settings/edit_requested": "on_settings_edit",
}
