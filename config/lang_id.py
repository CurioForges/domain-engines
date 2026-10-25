"""语言语义键 → 各引擎字符串，**只在本文件一张总表维护**，引擎里不用写 ``_LANG_ID_MAP``。
(自 src/common/lang_id.py 移植,业务零改;落 engines/ 与引擎同层,引擎类引用换新路径。)

实例方法里::

    lang = LangId.ZH.resolve()

栈上认出当前引擎类，到总表里查 ``(引擎类, LangId)``；没有则回退枚举短码。
显式：``LangId.ZH.resolve(owner=WhisperEngine)``。

新增引擎或新语言：只改 ``_build_engine_lang_table`` 里的 ``rows`` 列表。
"""

from __future__ import annotations

import inspect
from enum import StrEnum
# -----------------------------------------------------------------------------
# 总表：引擎类 → { LangId: 该引擎要的字符串 }
# 懒加载避免 ``lang_id`` 与 ``engines`` 循环 import。
# -----------------------------------------------------------------------------

_ENGINE_LANG_TABLE: dict[tuple[type, LangId], str] | None = None


def _build_engine_lang_table() -> dict[tuple[type, LangId], str]:
    from domains.engines.llm.translation import TranslationEngine
    from domains.engines.media.whisper_asr import WhisperEngine

    rows: list[tuple[type, dict[LangId, str]]] = [
        (
            WhisperEngine,
            {
                LangId.ZH: "zh",
                LangId.EN: "en",
                LangId.JA: "ja",
                LangId.KO: "ko",
                LangId.YUE: "yue",
                LangId.FR: "fr",
                LangId.DE: "de",
                LangId.ES: "es",
                LangId.PT: "pt",
                LangId.RU: "ru",
                LangId.AR: "ar",
            },
        ),
        (
            TranslationEngine,
            {
                LangId.ZH: "简体中文",
                LangId.EN: "English",
                LangId.JA: "日语",
                LangId.KO: "韩语",
                LangId.YUE: "粤语",
                LangId.FR: "法语",
                LangId.DE: "德语",
                LangId.ES: "西班牙语",
                LangId.PT: "葡萄牙语",
                LangId.RU: "俄语",
                LangId.AR: "阿拉伯语",
            },
        ),
    ]

    out: dict[tuple[type, LangId], str] = {}
    for engine_cls, m in rows:
        for lid, s in m.items():
            out[(engine_cls, lid)] = s
    return out


def _get_engine_lang_table() -> dict[tuple[type, LangId], str]:
    global _ENGINE_LANG_TABLE
    if _ENGINE_LANG_TABLE is None:
        _ENGINE_LANG_TABLE = _build_engine_lang_table()
    return _ENGINE_LANG_TABLE


def _lookup(owner_cls: type, lid: LangId) -> str | None:
    """先精确匹配，再沿 MRO 找父类（子类引擎可继承映射）。"""
    table = _get_engine_lang_table()
    for base in owner_cls.__mro__:
        hit = table.get((base, lid))
        if hit is not None:
            return hit
    return None


def _caller_owner_class() -> type | None:
    """调用 ``resolve`` 的上一帧：``self`` 所在类或 ``cls``。"""
    f = inspect.currentframe()
    if f is None:
        return None
    try:
        f = f.f_back
        if f is None:
            return None
        loc = f.f_locals
        inst = loc.get("self")
        if inst is not None:
            return type(inst)
        cls = loc.get("cls")
        if isinstance(cls, type):
            return cls
        return None
    finally:
        del f


class LangId(StrEnum):
    ZH = "zh"
    EN = "en"
    JA = "ja"
    KO = "ko"
    YUE = "yue"
    FR = "fr"
    DE = "de"
    ES = "es"
    PT = "pt"
    RU = "ru"
    AR = "ar"
    AUTO = "auto"

    def resolve(self, *, owner: type | None = None) -> str:
        cls = owner or _caller_owner_class()
        if cls is not None:
            hit = _lookup(cls, self)
            if hit is not None:
                return hit
        return str(self.value)


__all__ = ["LangId"]
