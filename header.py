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

# ── 纪律声明(宪法铁律 4/5,内核 atelier_core.discipline 按 AST 读)─────────────────────
PUBLIC = ("*",)                 # 纯函数库整体公开,根即接口(GPU 重引擎另受铁律 5 约束:只准本域与 pipelines/)
VENDORED = ("media/indextts", "media/rife_hdv3")   # 随域携带的第三方代码(子模块 / 移植的上游实现),免扫
FRAMEWORK_HELPERS = {
    "base.device": "引擎基类·设备:import torch 做选卡/显存回收,不载权重",
    "base.concurrent": "引擎基类·批量并发:import torch 查卡数/子进程钉卡,不载权重(权重由引擎类在 worker 内自载)",
    "media.qwen_image21._common": "Qwen-Image-2.1 引擎族共用的张量/图像工具(flatten_rgba 等),不载权重",
}
STATE_ALLOWED = {
    ("base.quiet", "_PROXIES_INSTALLED"): "stdout/stderr 线程局部代理是否已装(基础设施标志)",
    ("base.quiet", "_STDOUT_PROXY"): "stdout 线程局部代理对象(日志基础设施,非模型)",
    ("base.quiet", "_STDERR_PROXY"): "stderr 线程局部代理对象(日志基础设施,非模型)",
    ("base.gates", "_heavy_gate_depth"): "重推理闸嵌套计数(运行时闸本身)",
    ("lang_id", "_ENGINE_LANG_TABLE"): "引擎类×语种→代码的静态映射表(惰性构建一次),不含模型",
    ("llm.llm_base", "_ENGINE_CFG"): "engines_settings 配置快照(模型名/host 字符串),不含模型",
}
