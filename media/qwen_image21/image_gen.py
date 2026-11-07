"""ImageGenEngine:通用图片生成/编辑引擎(Qwen-Image-2.1),对外只要「提示词 + 参考图 + 画幅」。

**文生图还是编辑,不用调用方选**:给了参考图就是编辑、没给就是文生图,由官方管线按
``image is not None`` 自己切;本引擎只负责把三个阶段串起来。参考图支持多张(官方最多 10 张)。

三阶段各自独占显存跑完即退(引擎=GPU 模型生命周期单元,子进程隔离、退出即回收):
  ① [[QwenImage21TextEncodeEngine]] TE 跨双卡 → embeds(CPU 张量)
  ② [[QwenImage21DenoiseEngine]] transformer 跨双卡(+VAE 仅编码条件图)→ 潜变量(CPU 张量)
  ③ [[QwenImage21DecodeEngine]] 只载 VAE,独占整卡解码 → 成品图
为何这么拆见各引擎文档串。一句话:TE 17G 与 transformer 13.2G 都装不进单卡且不能共存,
解码的大块激活又要和 transformer 抢卡。
批量出多个画幅时**按阶段批处理**(一次编码 N 条 → 一次去噪 N 张 → 一次解码 N 张),
三次加载摊给 N 张,比逐张走完整管线省。

自身无权重(_load_impl 仅置标记),继承 BaseModel 取统一生命周期日志 + 心跳(分钟级重活)。
"""
from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

from ...base import BaseModel
from ._common import (COND_RESOLUTION_MAX, DECODE_TILING_MP, NEG, OUTPUT_RESOLUTION,
                      TURBO_STEPS, resize_conditions, target_size)


class ImageGenEngine(BaseModel):
    """通用图片引擎:提示词(+参考图)(+画幅列表)→ 每画幅一张图。任意域可调用(执行槽串行)。
    
    接口地址：engines.ImageGenEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      无额外参数。
    
    推理参数（data.kwargs）：
      prompt：str；必填。
      images：Optional[list]；可省略，默认 None。
      ratios：Optional[list[str]]；可省略，默认 None。
      negative：Optional[str]；可省略，默认 NEG。
      output_dir：str | Path | None；可省略，默认 None。
      steps：int；可省略，默认 40。
      cfg：float；可省略，默认 4.0。
      seed：int；可省略，默认 0。
      output_resolution：int；可省略，默认 OUTPUT_RESOLUTION。
      turbo：bool；可省略，默认 True。
    
    参数与结果说明：
    提示词(+参考图列表)(+画幅列表)→ ``{"images": {画幅: PIL}, "outputs": {画幅: 路径}}``。
    
    Args:
        prompt:   正向提示词(只写"要什么";否定项交 ``negative``)。
        images:   参考图(PIL 或路径)列表;**给了=编辑模式,不给=文生图**。最多 10 张。
        ratios:   出图画幅,如 ``["16:9", "1:1"]``;缺省 ``["16:9"]``。
        output_dir: 给了就把每张按 ``<画幅>.png`` 落盘。
        turbo:    用 6 步加速 LoRA(默认开,实测对基座 40 步加速 9.7×、质量合格)。
            **开 turbo 时 ``negative`` 被忽略**——它 true_cfg_scale=1.0 不做 CFG,
            负面提示词根本不参与计算,留着只会误导读代码的人以为它在起作用。
        output_resolution: 边长预算,**同时**定条件图与出图尺寸(官方单旋钮语义)。
            默认 1024 面向封面;密集小字的信息图须抬高(实测见 _common 注释)。
    
    ⚠ ``ratios`` 给多个画幅时,条件图只按**源图自身宽高比**算一次、全批共用(与官方一致),
    但目标块的网格随画幅变——只有画幅与源图同比例的那张能做到条件/目标网格同尺寸。
    
    返回值：
      dict[str, Any]
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    HEAVY_INFERENCE = True     # 内部按需起三个重引擎
    VRAM_GB = 0.0              # 自身不载权重;显存由子引擎各自声明
    # 本编排器**自身**也要那套依赖:它算出图尺寸时用的是官方 calculate_dimensions
    # (刻意引用官方实现以免尺寸口径分叉,见 _common),而那在主环境里不存在。
    # 所以它和三个子引擎同属 qwen21 环境,不是"只编排不碰依赖"的纯壳。
    MULTI_STAGE = True         # 编码→去噪→解码三阶段顺序占卡;不可复制、不接受批量
    ENV = 'hf5-media'

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        self.model = True
        self._model_source = "orchestrator(QwenImage21 三阶段)"

    def _infer_impl(  # type: ignore[override]
        self,
        prompt: str,
        images: Optional[list] = None,
        ratios: Optional[list[str]] = None,
        negative: Optional[str] = NEG,
        output_dir: str | Path | None = None,
        outputs: Optional[dict[str, str]] = None,
        output_format: Optional[str] = None,
        steps: int = 40,
        cfg: float = 4.0,
        seed: int = 0,
        output_resolution: int = OUTPUT_RESOLUTION,
        turbo: bool = True,
    ) -> dict[str, Any]:
        """提示词(+参考图列表)(+画幅列表)→ ``{"images": {画幅: PIL}, "outputs": {画幅: 路径}}``。

        Args:
            prompt:   正向提示词(只写"要什么";否定项交 ``negative``)。
            images:   参考图(PIL 或路径)列表;**给了=编辑模式,不给=文生图**。最多 10 张。
            ratios:   出图画幅,如 ``["16:9", "1:1"]``;缺省 ``["16:9"]``。
            output_dir: 给了就把每张按 ``<画幅>.png`` 落盘。
            turbo:    用 6 步加速 LoRA(默认开,实测对基座 40 步加速 9.7×、质量合格)。
                **开 turbo 时 ``negative`` 被忽略**——它 true_cfg_scale=1.0 不做 CFG,
                负面提示词根本不参与计算,留着只会误导读代码的人以为它在起作用。
            output_resolution: 边长预算,**同时**定条件图与出图尺寸(官方单旋钮语义)。
                默认 1024 面向封面;密集小字的信息图须抬高(实测见 _common 注释)。

        ⚠ ``ratios`` 给多个画幅时,条件图只按**源图自身宽高比**算一次、全批共用(与官方一致),
        但目标块的网格随画幅变——只有画幅与源图同比例的那张能做到条件/目标网格同尺寸。
        """
        from PIL import Image
        from .decode import QwenImage21DecodeEngine
        from .denoise import QwenImage21DenoiseEngine
        from .text_encode import QwenImage21TextEncodeEngine

        if turbo and (steps, cfg) != (TURBO_STEPS, 1.0):
            # turbo 的步数/sigmas/cfg 由 LoRA 训练配置锁死,不可调(动低噪节点会让每张图明显变软,
            # 开 CFG 官方明说无用)。**在此就地解析**而不是让下游默默改写 —— 否则入口日志会打出
            # 调用方传的 40 步、出口打 6 步,同一次推理两行日志自相矛盾。
            logger.info("ImageGenEngine: turbo 锁定 步=%d cfg=1.0(忽略传入的 步=%d cfg=%.1f)", TURBO_STEPS, steps, cfg, extra={'layer': "ENGINES", 'component': "ImageGenEngine"})
            steps, cfg = TURBO_STEPS, 1.0
        if turbo and negative:
            logger.info("ImageGenEngine: turbo 不做 CFG,负面提示词不生效,已忽略", extra={'layer': "ENGINES", 'component': "ImageGenEngine"})
            negative = None
        keys = list(ratios or ["16:9"])
        sizes = {k: target_size(k, output_resolution) for k in keys}
        conds: list = []
        cond_res = output_resolution
        if images:
            pil = [im if isinstance(im, Image.Image) else Image.open(Path(im)) for im in images]
            # 与去噪侧同一份像素:此处按官方口径预 resize(内部先转 RGBA,与官方 __call__ 一致——
            # 别提前 convert("RGB"),那会把 alpha 丢掉),去噪内部再 resize 即幂等。
            # 默认跟随出图档位(官方单旋钮语义),但**封顶**:2K 出图时条件图若也跟到 2K,
            # 序列里一半 token 花在条件图上,实测顶满 32G 跑不动;封顶后跑通且标注零错字。
            # 详见 _common.COND_RESOLUTION_MAX。
            cond_res = min(output_resolution, COND_RESOLUTION_MAX)
            conds = resize_conditions(pil, cond_res)
        t0 = time.monotonic()

        # 阶段边界:phase=`stage:start/finish:<call_id>`，与调用同 id，前端据此把三段折进调用卡。
        from ...execution.call_context import current as _current_call
        op_id = _current_call() or ''

        def mark(index: int, name: str, status: str) -> None:
            logger.info('阶段 %d/3 %s·%s', index, name, '开始' if status == 'start' else '完成', extra={'layer': 'ENGINES', 'component': 'ImageGenEngine', 'phase': f'stage:{status}:{op_id}' if op_id else ''})

        # ① 编码(整批共用一份 embeds:同一提示词 + 同一组参考图,与画幅无关)
        mark(1, '文本编码', 'start')
        with QwenImage21TextEncodeEngine() as te:
            emb = te.infer(prompt=prompt, images=conds or None, negative=negative)
        mark(1, '文本编码', 'finish')

        # ② 去噪:逐画幅(尺寸不同,不能合批);transformer 只加载一次
        mark(2, '去噪', 'start')
        lat: dict[str, Any] = {}
        with QwenImage21DenoiseEngine(turbo=turbo) as dn:
            for i, k in enumerate(keys):
                # 管线内部只用这个值 resize 条件图(出图尺寸由 size 显式给定后不再看它),
                # 必须与上面预 resize 同值 → TE 与去噪看到的条件图完全一致。
                # **每画幅独立抽签**:seed + i。种子决定构图倾向(实测:同一底图同一提示词,
                # 换种子能让标题从小字变成大字带底板),若四个画幅共用一个种子,一次坏抽签
                # 就让四张一起坏;各自偏移则彼此独立,整批全废的概率大幅下降。
                lat[k] = dn.infer(images=conds or None, size=sizes[k], steps=steps, cfg=cfg,
                                  seed=int(seed) + i, output_resolution=cond_res, **emb)
        mark(2, '去噪', 'finish')

        # ③ 解码:逐画幅;VAE 只加载一次。**tiling 由出图尺寸显式决定**——独占整卡也不够:
        # 解码的单次大块激活在 3.69MP 时要 3.96GiB 连续显存,实测爆卡。决定放在编排层而不是
        # 埋进解码引擎,是为了让"这张图开了分块、可能有接缝"这件事在调用链上看得见。
        mark(3, '解码', 'start')
        out_dir = Path(output_dir) if output_dir else None
        if outputs is not None:
            missing = [k for k in keys if k not in outputs]
            if missing:
                raise ValueError(f"ImageGenEngine: outputs 缺少画幅 {missing}")
        res_img: dict[str, Any] = {}
        res_out: dict[str, str] = {}
        with QwenImage21DecodeEngine() as vd:
            for k in keys:
                if outputs is not None:
                    op = Path(outputs[k])
                else:
                    op = (out_dir / f"{k.replace(':', '_')}.png") if out_dir else None
                w_k, h_k = lat[k]["size"]
                tiling = (w_k * h_k / 1e6) > DECODE_TILING_MP
                if tiling:
                    logger.info("ImageGenEngine: %s 出图 %dx%d(%.2fMP)超过 %.1fMP,解码开分块"
                                "(可能有接缝)", k, w_k, h_k, w_k * h_k / 1e6, DECODE_TILING_MP, extra={'layer': "ENGINES", 'component': "ImageGenEngine"})
                if op:
                    op.parent.mkdir(parents=True, exist_ok=True)
                r = vd.infer(latents=lat[k]["latents"], size=lat[k]["size"], output=op,
                             tiling=tiling, output_format=output_format)
                res_img[k] = r["image"]
                if op:
                    res_out[k] = str(op)
        mark(3, '解码', 'finish')

        logger.info("ImageGenEngine: %s %d 画幅 %s turbo=%s 总耗时=%.1fs", "编辑" if conds else "文生图", len(keys), keys, turbo, time.monotonic() - t0, extra={'layer': "ENGINES", 'component': "ImageGenEngine"})
        return {"images": res_img, "outputs": res_out}
