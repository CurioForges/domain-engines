"""engines 域存储声明 —— 全局引擎设置(engines_settings 单行信封)。

引擎库本体保持纯净(**永不读写本表**);本声明是"喂引擎的人"的统一取值源:
  · 拥有域写方 = 组装点用 core.settings 底座接的通用 owner(engines 无 impl/服务);
  · 读方 = 各调用域(task 管线步等)`SettingsStore.peek` 后经构造参数注入引擎;
  · 兜底 = 引擎构造参数缺省时走 `llm_base.ollama_host()`(OLLAMA_HOST 环境变量
    → localhost),保证引擎库单独拎走仍可用(可移植性)。
权威取值链:engines_settings(前端可改)→ 构造注入 → env/默认。
"""

from __future__ import annotations

from pydantic import Field

from ..core.contracts import Record
from .llm.llm_base import ollama_host

DOMAIN = "engines"


class EngineSettings(Record):
    """全局引擎运行时设置(**非密钥**;所有用到该资源的引擎共用的部署事实)。"""

    # ollama 推理服务端点(全部 LLM 引擎共用);默认取库内唯一兜底源(env→localhost)
    ollama_host: str = Field(default_factory=ollama_host)
    # ollama 模型名(部署事实:机器上装了哪个档位;算法选型类模型名不在此,留代码)
    llm_general_model: str = "qwen3.6:27b"          # 主力大模型(翻译/术语/选题/编排)
    vision_model: str = "gemma4:12b"                # 视觉校验(封面乱码检查)
    embedding_model: str = "qwen3-embedding:0.6b"   # 向量嵌入(资讯聚类)


TABLES = {
    "engines_settings": {
        "kinds": {"settings": EngineSettings},
        "indexes": {},
    },
}
