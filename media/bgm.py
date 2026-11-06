"""BgmEngine:背景音乐与音效引擎(news_digest N06)——**预留位,尚未实现生成**。
(自 src/engines/bgm_engine.py 移植:预留位原样。)

规划:为一期简报生成/挑选背景音乐(按时长铺满)+ 关键节点音效(片头 whoosh、转场、数据卡叮),
输出一条与成片等长的 BGM/SFX 混合音轨,交由 N07 装配时以低音量垫入语音之下。

当前为占位实现:``infer()`` 返回 ``{"bgm_path": None}``(无 BGM),N07 检测到 None 即跳过垫乐,
成片只含语音。待生成方案(如 MusicGen/AudioLDM 本地推理 或 曲库+规则拼接)确定后在此落地,
管线与 N07 装配逻辑无需改动(接口已对齐)。

用法(接口已定,便于后续无缝替换):
    with BgmEngine() as bgm:
        res = bgm.infer(input_data={"duration": 194.0, "mood": "科技/明快",
                                    "cues": [{"t": 0.0, "sfx": "intro"}, ...]})
    # → {"bgm_path": Path | None, "duration": float}
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)


class BgmEngine:
    """背景音乐/音效引擎(预留)。当前不生成,返回空 BGM。"""

    def __enter__(self) -> "BgmEngine":
        return self

    def __exit__(self, *exc) -> bool:
        return False

    def infer(self, input_data: dict[str, Any] | None = None, **_ignored: Any) -> dict[str, Any]:
        """预留:目标 = 生成与成片等长的 BGM+SFX 音轨。当前返回无 BGM。"""
        dur = float((input_data or {}).get("duration") or 0.0)
        logger.info("BgmEngine: 预留位(未生成 BGM),时长目标=%.1fs → 无垫乐", dur, extra={'layer': "ENGINES", 'component': "BgmEngine"})
        return {"bgm_path": None, "duration": dur}
