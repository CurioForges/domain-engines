"""engines 域存储声明 —— 全局引擎设置(engines_settings 单行信封)。

引擎库本体保持纯净(**永不读写本表**);本声明是"喂引擎的人"的统一取值源:
  · 拥有域写方 = 组装点用 core.settings 底座接的通用 owner(engines 无 impl/服务);
  · 读方 = 各调用域(task 管线步等)`SettingsStore.peek` 后经构造参数注入引擎;
  · 兜底 = 引擎构造参数缺省时走 `llm_base.ollama_host()`(OLLAMA_HOST 环境变量
    → localhost),保证引擎库单独拎走仍可用(可移植性)。
权威取值链:engines_settings(前端可改)→ 构造注入 → env/默认。
"""

from __future__ import annotations

from typing import ClassVar

from pydantic import Field

from atelier_core.core.contracts import Record, Setting
from .llm.llm_base import ollama_host

DOMAIN = "engines"


class EngineSettings(Record):
    """全局引擎运行时设置(部署事实;所有用到该资源的引擎共用)。

    **多为非密钥**(端点/模型名),但 ``term_cloud_api_key`` 是**密钥例外**:为满足"前端直接
    配置云端凭据"随 model/base_url 同处入库——store.db 因此须当密钥文件对待(与
    ``platform_adapters.Cookies`` 同例,同一方代码/同信任边界故可接受)。前端设置页只回显、
    不外泄该字段值。"""

    SECTION_LABEL: ClassVar[str] = "引擎(全局)"

    # ollama 推理服务端点(全部 LLM 引擎共用);默认取库内唯一兜底源(env→localhost)
    ollama_host: str = Setting(label="Ollama 地址", default_factory=ollama_host)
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
    # 封面模式:开=封面引擎生成本地化封面(OCR 读文案→结合简介/口播翻译→FireRed 换字+逐比例重构);
    # 关=原封面直接按各比例居中裁切直通(不改文案、不上引擎,快且保真)。
    cover_localize: bool = Setting(True, widget="toggle", label="封面本地化引擎",
                                   help="开=引擎生成本地化封面;关=原封面直接裁切各比例直通(不改文案)")


TABLES = {
    "engines_settings": {
        "kinds": {"settings": EngineSettings},
        "indexes": {},
    },
}
