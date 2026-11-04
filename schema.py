"""engines 域设置模型。

字段与 UI 元数据由本域声明；启动时注册到 Web 域，由 Web 域统一保存。
旧本域表保留为一次性迁移来源，不再由运行时设置读取或写入。
"""

from __future__ import annotations

from typing import ClassVar

import typing

from pydantic import BaseModel, ConfigDict, Field
from pydantic_core import PydanticUndefined

def Setting(default: typing.Any = PydanticUndefined, *, label: str, widget: str = "auto",
            options: "list | str | None" = None, secret: bool = False, hidden: bool = False,
            help: str = "", default_factory: typing.Any = None) -> typing.Any:
    """声明一个自带 UI 元数据的设置字段（Web 域接收后校验并渲染）。"""
    ui = {"label": label, "widget": widget, "options": options,
          "secret": secret, "hidden": hidden, "help": help}
    if default_factory is not None:
        return Field(default_factory=default_factory, json_schema_extra={"ui": ui})
    return Field(default, json_schema_extra={"ui": ui})


class Record(BaseModel):
    """存储载荷基类：不可变、禁未声明字段——形状即契约，写入时按声明校验。"""

    model_config = ConfigDict(frozen=True, extra="forbid")
from domains.engines.config.llm_config import ollama_host

DOMAIN = "engines"


class EngineSettings(Record):
    """全局引擎运行时设置(部署事实;所有用到该资源的引擎共用)。

    Hugging Face Token、Ollama Token 与术语云端 API Key 为密钥字段，由 Web 统一保存，
    仅供本域通过内核读取；HTTP 设置接口只返回是否已配置，不回显明文。"""

    SECTION_LABEL: ClassVar[str] = "引擎(全局)"

    huggingface_token: str = Setting("", label="HUGGINGFACE_TOKEN", secret=True,
        help="Hugging Face 访问令牌；受限模型还需在模型页面接受许可。留空沿用启动环境，保存后下一次调用生效。")
    models_dir: str = Setting("", label="模型权重目录",
        help="模型及下载缓存的根目录；相对路径以项目根目录为准。留空沿用 GCP_MODELS_DIR，缺省 checkpoints。保存后下一次调用生效，不移动已有权重。")

    # ollama 推理服务端点(全部 LLM 引擎共用);默认取库内唯一兜底源(env→localhost)
    ollama_host: str = Setting(label="LLM 服务地址", default_factory=ollama_host,
        help="本机回环地址且未带 /v1 时探测 Ollama 原生接口，仅此模式卸载模型。局域网、远程及 /v1 地址使用 OpenAI 兼容接口；未带 /v1 时自动补齐。")
    ollama_token: str = Setting("", label="LLM Token（Ollama / OpenAI）", secret=True,
        help="两种接口共用的访问令牌，以 Authorization: Bearer 发送。留空沿用启动环境 OLLAMA_API_KEY；本地无鉴权服务可留空。保存后下一次调用生效。")
    # ollama 模型名(部署事实:机器上装了哪个档位;算法选型类模型名不在此,留代码)
    llm_general_model: str = Setting("qwen3.6:27b", label="主力大模型(视频翻译·日报编排)",
                                     help="TranslationEngine + 日报 curator/director 自读")
    vision_model: str = Setting("gemma4:12b", label="通用/视觉模型(视频元数据·封面)",
                                help="LLMGeneralEngine(元数据/编排)+ 封面标题与乱码视觉校验 自读")
    embedding_model: str = Setting("qwen3-embedding:0.6b", label="向量嵌入模型(日报聚类)",
                                   help="仅日报 news_collect 聚类用")
    # 术语云端翻译引擎(B 路线:带上下文译新术语,接更大规模外部模型保绝对准确)——前端可配,
    # 三者空任一 = B 停用(仅 C+A 生效)。base_url 用 OpenAI 兼容端点。
    term_cloud_base_url: str = Setting("", label="术语云端翻译 Base URL", help="OpenAI 兼容端点;与模型/Key 三者空任一则停用")
    term_cloud_model: str = Setting("", label="术语云端模型名")
    term_cloud_api_key: str = Setting("", label="术语云端 API Key", secret=True, help="⚠ 密钥例外入库")
    term_cloud_temperature: float = Setting(0.0, label="术语翻译温度", help="求确定性,默认 0")
    # 注:封面是否产出由**每任务开关**(封面产出 cover_generate,新建任务表单)控制;
    # 产出即本地化(有真源封面→引擎换字重构,截帧兜底→裁切直通),不再有全局"封面本地化"设置
    # (原 cover_localize 与每任务封面产出语义冲突,已移除)。


TABLES = {
    "engines_settings": {
        "kinds": {"settings": EngineSettings},
        "indexes": {},
    },
}
