"""VideoGenEngine:MiniMax H3 通用视频生成引擎(带立体声音轨),对外只要「提示词(+ 首帧 / 尾帧 / 参考图)+ 画布 + 时长」。

设计全文:``engines/docs/minimax-h3-video-engine.md``(§10 去噪阶段定稿,§11 主链路定稿)。

**工作流不用调用方选**:给了参考图 = ref2va;给了首帧或尾帧 = fl2va(首帧续接 / 首尾帧 / 尾帧收束);都不给 = t2va。
首尾帧的用途是**同镜头续接以延长时长**:上一段的无损末帧(本引擎输出的 ``*_last.png``)作下一段首帧。

**三种工作流同一条链路(2026-10-05 用户定)**,模式只决定"条件"(纯文本 / 关键帧 / 参考图),其余一概相同:
  ⓪ 条件(唯一按模式不同的一步):关键帧 / 参考图缩放(官方 before_encode,本进程 CPU)→ ① H3TextEncodeEngine
     (Qwen3-VL int8 截断版,两卡按层切分)→ ①* H3KeyframeEncodeEngine(关键帧 / 参考图 VAE 编码)。
     在**第一遍画布(目标的一半)与目标画布上各做一次**(两画布共用一次引擎载入),修整时条件按目标画布重新编码。
  ② 准备(官方 prepare_* / set_timesteps,本进程 CPU)→ 第一遍序列行数超容量即显式拒绝
  ②' H3ModulationEngine  AdaLN 调制表(两遍的时间步一次算齐)
  ③ H3DenoiseEngine      第一遍:目标一半画布(1920×1088 → 960×544)从纯噪声生成,加速 LoRA 官方网格
  ③' H3LatentUpscaleEngine 潜空间 2× → 目标画布上从 σ ``REFINE_SIGMA``(0.8)修整到 0,超容量自动按时间窗切块
     (``refine.py``:条件行 = 关键帧 / 参考图 / 上一窗口钉住帧,音频锁定为第一遍结果);每窗起一次去噪引擎
  ④ H3DecodeEngine       视频 + 音频解码,直接落盘
每个阶段都是独立子进程的重引擎,跑完即退、显存完整回收;阶段间只传 CPU 数据。DiT / LoRA 按变体:
t2va、fl2va = FL2VA DiT + 8 步 LoRA;ref2va = Ref2VA DiT + 4 步 LoRA(两遍同一套)。

选这条链路的依据(实测,官方复现样例,设计文档 §11):当前 8 步 LoRA 训练分辨率 544p,在 544p 一遍最稳;放大到 1088p
修整后同尺寸对比细节明显多于 768p 各方案。缺省 1920×1088 × 8 秒约 26 分钟。
保留的非官方对照:自研自适应步长(``first_pass`` / ``refine_mode="adaptive"``,缺省不用,框架留作他用)。
"""
from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Optional

from ...base import BaseModel

logger = logging.getLogger(__name__)
_KW = {"extra": {"layer": "ENGINES", "component": "VideoGenEngine"}}


@contextmanager
def _stage(engine):
    """Run an H3 stage in the legacy pickle RPC subprocess, not a WorkerSession.

    The stage engines are already in the h3 worker's environment and exchange
    PipelineState/scheduler/tensor dictionaries, which the cross-environment
    JSON codec cannot represent.  Clearing the instance ENV skips the nested
    WorkerSession and lets BaseModel's single-infer subprocess keep the original
    pickle transport and process-scoped GPU cleanup.
    """
    engine.ENV = ""
    with engine as loaded:
        yield loaded


def _sigma_grid(start: float):
    """误差控制自适应步长可落的 σ 格点(升序,含 0 与起点;调制表按它预算)。σ ≥ 0.9 加密到 0.0025
    (官方 50 步在高 σ 段极细,σ=0.99 处约 0.002),其下 0.01。"""
    import torch
    coarse = torch.arange(0, 90, dtype=torch.float64) / 100                       # 0 .. 0.89
    fine = 0.9 + torch.arange(0, 40, dtype=torch.float64) * 0.0025                # 0.9 .. 0.9975
    g = torch.cat([coarse, fine])
    g = torch.cat([g[g < start - 1e-9], torch.tensor([start], dtype=torch.float64)])
    return g.to(torch.float32)


class VideoGenEngine(BaseModel):
    """提示词(+ 首帧 / 尾帧 / 参考图)→ 视频(mp4,已封装立体声)+ wav + 无损末帧 PNG。仅管线上下文可用。"""

    HEAVY_INFERENCE = True     # 内部按阶段起重引擎
    VRAM_GB = 0.0              # 自身不载权重;显存由各阶段引擎各自声明
    ENV = "h3"                 # 编排器自身要跑官方的关键帧缩放与准备步骤(diffusers 0.40,主环境没有)
    MULTI_STAGE = True         # 内部逐阶段起子引擎,整体不可复制、也不接受 batch

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        self.model = True
        self._model_source = "orchestrator(MiniMax H3 分阶段)"

    def _infer_impl(  # type: ignore[override]
        self,
        prompt: str,
        output: str,
        first_frame: Any = None,
        last_frame: Any = None,
        references: Optional[list] = None,
        width: int = 1920,
        height: int = 1088,
        num_frames: int = 192,
        seed: int = 0,
        auto_instruction: bool = True,
        reference_short_edge: int = 768,
        refine_start: Optional[float] = None,
        max_rows: Optional[int] = None,
        resume_from: Optional[str] = None,
        refine_mode: str = "lora",
        first_pass: str = "official",
        adaptive_rtol: float = 0.05,
        adaptive_atol: float = 0.01,
        first_step: float = 0.02,
    ) -> dict:
        """
        Args:
            prompt: 官方格式的提示词(t2va / fl2va 见 base/docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md;
                ref2va 按全参考格式,见 ..._ref_en.md)。
            output: 输出路径前缀(不含扩展名),同目录放阶段中间文件。
            first_frame / last_frame: 关键帧(PIL 或图片路径);给了即 fl2va。
            references: 参考图列表(PIL 或路径,最多 9 张,按提示词里 ``<Picture N>`` 的顺序)→ ref2va。不可与首尾帧同用。
            width / height: 输出画布,缺省 1920×1088;须为 64 的倍数(第一遍在一半画布上生成,仍须 32 对齐)。
            num_frames: 帧数(24fps;官方取 17n+5 且在 120–360 之间,即 5.0–15.0 秒)。
            auto_instruction: fl2va 时若提示词首行不是官方关键帧对齐指令,自动补上(官方要求它必须是首行)。
            reference_short_edge: 参考图短边(官方 diffusers 可配项 ``reference_image_short_edge``,缺省 2048)。
                本引擎默认 768:2048 时一张 16:9 参考图约 7,300 个 token,4 张就在文本编码的视觉塔里撑爆 16G 卡
                (2026-09-29 实测 OOM),且每张 7,300 行挤占去噪容量;768 时每张约 1,000 行。
            refine_start: 修整起点 σ,缺省 ``REFINE_SIGMA``(0.8)。``refine_mode="lora"`` 时须是该变体加速 LoRA
                网格上的点(LoRA 只蒸馏过这些点,不在网格上即报错);``"adaptive"`` 时取 (0, 1) 任意值。
            max_rows: 临时覆盖容量上限(测试切块用);缺省按每卡可用显存现算。
            resume_from: 接着处理——之前某次运行存在阶段目录的 ``h3_latents_<宽>x<高>.pt``(干净视频潜变量 + 音频),
                跳过第一遍。目标画布是它的 2 倍 → 放大 + 修整;同尺寸 → 不放大,原尺寸重修(须 ``refine_mode="adaptive"``
                并给 ``refine_start``)。提示词与条件须与原运行一致。
            refine_mode: ``"lora"``(缺省)= 加速 LoRA 网格从 ``refine_start`` 起的末尾几步;``"adaptive"`` = 不挂 LoRA
                的基础模型、**误差控制自适应步长**(``dit._adaptive_loop``,非官方):官方 Euler 求解器 + Euler/Heun 之差
                估局部误差,``adaptive_rtol`` / ``adaptive_atol`` 即质量旋钮,σ 量化到 ``_sigma_grid`` 格点。
            first_pass: 第一遍走法。``"official"`` = 加速 LoRA 官方时间表;``"adaptive"`` = 不挂 LoRA 的基础模型、
                误差控制自适应步长(σ 从 1 走到 0,首步 ``first_step``;音频按官方双调度同步、一并计入误差)。
            adaptive_rtol / adaptive_atol: 误差控制的相对 / 绝对容差(缺省 0.05 / 0.01;DPM-Solver 自适应版推荐 rtol=0.05)。
        Returns:
            ``{"video", "audio", "last_frame", "width", "height", "num_frames", "seconds", "rows", "timings", ...}``
        """
        import copy

        import torch
        from diffusers import MiniMaxH3Scheduler
        from diffusers.modular_pipelines import PipelineState
        from diffusers.utils import load_image

        from . import _common as C
        from . import refine as R
        from .decode import H3DecodeEngine
        from .dit import H3DenoiseEngine, H3ModulationEngine
        from .encode import H3KeyframeEncodeEngine, H3TextEncodeEngine
        from .upscale import H3LatentUpscaleEngine
        from ...base import hf_offline

        t_all = time.monotonic()
        timings: dict[str, float] = {"encode_s": 0.0}
        out = Path(output)
        workdir = str(out.parent / f".{out.name}_h3")
        if references and (first_frame is not None or last_frame is not None):
            raise ValueError("references(ref2va)与首尾帧(fl2va)不能同用")
        if refine_mode not in ("lora", "adaptive"):
            raise ValueError(f"refine_mode 只能是 lora / adaptive,得到 {refine_mode!r}")
        if first_pass not in ("official", "adaptive"):
            raise ValueError(f"first_pass 只能是 official / adaptive,得到 {first_pass!r}")
        mode = ("ref2va" if references else
                "fl2va" if (first_frame is not None or last_frame is not None) else "t2va")
        variant = C.variant_of(mode)
        steps = C.STEPS[mode]

        # 画布:第一遍在目标的一半上生成;resume_from 时由存下的潜变量决定(2 倍 = 放大修整,同尺寸 = 原尺寸重修)
        resumed = None
        upscale = True
        if resume_from:
            resumed = torch.load(resume_from, weights_only=False)
            rw, rh = int(resumed["width"]), int(resumed["height"])
            if (width, height) == (rw, rh):
                upscale = False
                if refine_mode != "adaptive" or refine_start is None:
                    raise ValueError("同尺寸重修须 refine_mode='adaptive' 并给 refine_start(从多大的 σ 重新加噪)")
            elif (width, height) != (rw * 2, rh * 2):
                raise ValueError(f"resume_from 画布 {rw}x{rh} → 目标 {width}x{height} 既不是同尺寸也不是 2 倍")
            num_frames = int(resumed["num_frames"])
        elif width % 64 or height % 64:
            raise ValueError(f"画布须为 64 的倍数(第一遍在一半画布上生成,仍须 32 对齐),得到 {width}x{height}")
        w1, h1 = (width // 2, height // 2) if upscale else (width, height)

        def _prep(st, w, h, gen_seed):
            p = C.sub_pipeline(mode, steps["prep"])
            with hf_offline():
                p.update_components(
                    scheduler=MiniMaxH3Scheduler.from_pretrained(str(C.base_dir() / "scheduler")),
                    audio_scheduler=MiniMaxH3Scheduler.from_pretrained(str(C.base_dir() / "audio_scheduler")))
            kw = {"num_frames": num_frames, "num_inference_steps": C.VARIANTS[variant]["turbo_steps"]}
            if not steps["pre"]:
                kw.update(width=w, height=h)                 # fl2va / ref2va 的画布已由条件缩放定下
            st = p(state=st, generator=torch.Generator().manual_seed(int(gen_seed)), **kw)
            st.values.pop("generator", None)                 # 已用完;不跨进程传
            return p, st

        def _rows(st) -> int:
            return int(st.get("video_indices").numel() + st.get("audio_indices").numel() + st.get("text_indices").numel())

        refs = None
        if references:
            from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference
            refs = [MiniMaxH3ImageReference(image=r if hasattr(r, "size") else load_image(str(r))) for r in references]

        def _conditions(canvases: list[tuple[int, int]]) -> list:
            """⓪–①*:各画布上的条件(唯一按模式不同的一步)。文本 / 关键帧编码引擎各载一次,覆盖全部画布。"""
            nonlocal prompt
            sts = []
            for w, h in canvases:                            # ⓪ 关键帧 / 参考图缩放(CPU)
                st = PipelineState()
                if mode == "ref2va":
                    pre = C.sub_pipeline(mode, steps["pre"])
                    pre.register_to_config(reference_image_short_edge=int(reference_short_edge))
                    st = pre(state=st, references=refs, width=w, height=h, num_frames=num_frames)
                elif steps["pre"]:
                    kw: dict[str, Any] = {"width": w, "height": h}
                    if first_frame is not None:
                        kw["image"] = first_frame if hasattr(first_frame, "size") else load_image(str(first_frame))
                    if last_frame is not None:
                        kw["last_image"] = last_frame if hasattr(last_frame, "size") else load_image(str(last_frame))
                    st = C.sub_pipeline(mode, steps["pre"])(state=st, **kw)
                    if auto_instruction:
                        inst = C.align_instruction(tuple(st.get("keyframe_anchors")), C.snap_frames(num_frames) / C.FPS)
                        if not prompt.lstrip().startswith(inst[:40]):
                            prompt = f"{inst}\n\n{prompt}"
                sts.append(st)
            t0 = time.monotonic()
            with _stage(H3TextEncodeEngine()) as te:         # ① 编码
                sts = [te.infer(state=st, workflow=mode, prompt=prompt) for st in sts]
            timings["encode_s"] = round(time.monotonic() - t0, 1)
            if steps["kf"]:                                  # ①* 关键帧 / 参考图 VAE 编码
                t0 = time.monotonic()
                with _stage(H3KeyframeEncodeEngine()) as kf:
                    sts = [kf.infer(state=st, workflow=mode) for st in sts]
                timings["keyframe_s"] = round(time.monotonic() - t0, 1)
            return sts

        # ⓪–① 条件:第一遍画布 + 目标画布(resume_from 只需目标画布)
        canvases = ([] if resumed is not None else [(w1, h1)]) + [(width, height)]
        conds = _conditions(canvases)
        cond_refine = conds[-1]

        # ② 第一遍准备(CPU)+ 容量检查
        cap = int(max_rows) if max_rows else C.capacity_rows()        # None = 非双卡:不预检、修整不切窗
        prep1, state, rows1, need_t = None, None, 0, []
        if resumed is None:
            prep1, state = _prep(conds[0], w1, h1, seed)
            rows1 = _rows(state)
            if cap is not None and rows1 > cap:
                raise ValueError(f"第一遍序列 {rows1} 行超过容量上限 {cap} 行(按当前每卡可用显存算;空闲双卡约 768p × 8 秒):"
                                 f"请降低画布或时长,更长的镜头用首帧续接分段生成")
            plan = state.get("row_timestep_plan")
            logger.info("H3 第一遍准备:%s 画布 %sx%s %s 帧,序列 %d 行(上限 %s),去噪 %d 次", mode, state.get("width"),
                        state.get("height"), state.get("num_frames"), rows1, cap, len(plan), **_KW)
            need_t = [t for ts, _ in plan for t in ts]

        # 修整的 σ 段与目标画布上的准备(只取布局与条件;噪声与时间步由 refine 覆盖)
        start = C.REFINE_SIGMA if refine_start is None else float(refine_start)
        adaptive_grid = None
        if refine_mode == "lora":
            refine_sigmas = C.refine_grid(variant, start)
        else:
            if not 0.0 < start < 1.0:
                raise ValueError(f"refine_start 须在 (0, 1),得到 {start}")
            adaptive_grid = _sigma_grid(start)
            refine_sigmas = torch.stack([adaptive_grid[-1], adaptive_grid[0]])       # 仅供起点加噪;步子由 worker 定
        prep2, full = _prep(copy.deepcopy(cond_refine), width, height, seed)
        # 与修整 row_timestep_plan 同口径的 float32 张量(调制表按 float32 位模式查表)
        grid_t = adaptive_grid if adaptive_grid is not None else refine_sigmas[:-1]   # 自适应含 σ=0(t=1)
        need_t += list((1.0 - grid_t).to(torch.float32)) + [
            torch.tensor(prep2.keyframe_noise_aug, dtype=torch.float32), torch.tensor(1.0, dtype=torch.float32)]

        first_adaptive = None
        if first_pass == "adaptive" and resumed is None:
            sv, sa_ = float(prep2.scheduler.shift), float(prep2.audio_scheduler.shift)
            gv = _sigma_grid(1.0).to(torch.float64)                                 # 视频 σ 格点 0..1
            b = gv / (sv - (sv - 1) * gv)                                           # 反解官方偏移前的基础网格位置
            ga = (sa_ * b / (1 + (sa_ - 1) * b)).to(torch.float32)                  # 同位置的音频 σ
            gv = gv.to(torch.float32)
            first_adaptive = {"grid": (int(state.get("num_latent_frames")), int(state.get("latent_height")),
                                       int(state.get("latent_width"))),
                              "sigmas": [float(x) for x in gv], "audio_sigmas": [float(x) for x in ga],
                              "rtol": float(adaptive_rtol), "atol": float(adaptive_atol),
                              "first": float(first_step)}
            n_plan = sum(len(ts) for ts, _ in state.get("row_timestep_plan"))   # 换掉第一遍官方时间表那部分,保留修整部分
            need_t = (list((1.0 - gv).to(torch.float32)) + list((1.0 - ga[1:]).to(torch.float32))   # 含 σ=0(t=1)
                      + need_t[n_plan:])

        # ②' 调制表(两遍的时间步一次算齐)
        t0 = time.monotonic()
        with _stage(H3ModulationEngine(variant=variant)) as mod:
            table = mod.infer(timesteps=need_t)
        timings["modulation_s"] = round(time.monotonic() - t0, 1)

        # ③ 第一遍去噪;resume_from 时直接用存下的潜变量
        Path(workdir).mkdir(parents=True, exist_ok=True)
        workers = None
        if resumed is not None:
            state = PipelineState()
            state.set("latents", resumed["latents"])
            state.set("audio_latents", resumed["audio"])
            logger.info("H3 接着处理:从 %s(%sx%s)出发,%s", resume_from, w1, h1,
                        "放大修整" if upscale else "同尺寸重修", **_KW)
        else:
            t0 = time.monotonic()
            with _stage(H3DenoiseEngine(turbo=first_pass != "adaptive", variant=variant)) as dn:
                res = dn.infer(state=state, scheduler=prep1.scheduler, audio_scheduler=prep1.audio_scheduler,
                               table=table, workflow=mode, workdir=workdir, adaptive=first_adaptive)
            state = res["state"]
            workers = res.get("workers")
            timings["denoise_s"] = round(time.monotonic() - t0, 1)

        def _save_latents(w: int, h: int) -> None:
            # 干净潜变量 + 音频落阶段目录:可作 resume_from 接着放大修整,也用于排障
            torch.save({"latents": state.get("latents"), "audio": state.get("audio_latents"), "width": w,
                        "height": h, "num_frames": num_frames}, Path(workdir) / f"h3_latents_{w}x{h}.pt")

        if resumed is None:
            _save_latents(w1, h1)

        # ③' 潜空间 2× → 目标画布上按容量自动切窗修整(条件行:关键帧 / 参考图 / 上一窗口钉住帧;音频锁定)
        t0 = time.monotonic()
        lat = state.get("latents")
        if upscale:
            with _stage(H3LatentUpscaleEngine()) as up:
                big = up.infer(latents=lat, height=height // 16, width=width // 16)
        else:
            big = lat.float()                                                      # 同尺寸重修:不放大
        t_up = round(time.monotonic() - t0, 1)
        patch = tuple(prep2.patch_size)
        gen_clean = R.video_rows(big, patch)                                       # (T, 每帧行数, 行宽)
        audio = R.audio_rows(state.get("audio_latents"), prep2.audio_channels, prep2.audio_latent_channels)
        if audio.shape[0] != full.get("audio_indices").numel():
            raise RuntimeError(f"两遍音频行数不一致:{audio.shape[0]} ≠ {full.get('audio_indices').numel()}")
        n_frames, rpf = gen_clean.shape[:2]
        rows = _rows(full)
        wins = R.plan_windows(n_frames, rpf, rows - n_frames * rpf, rows if cap is None else cap, overlap=R.CLIP_LATENTS)
        logger.info("H3 修整:%s %sx%s,整段 %d 行(上限 %s)→ %d 个窗口 %s,修整 sigma %s", mode, width, height, rows, cap,
                    len(wins), [(w.start, w.end, w.pinned) for w in wins], [round(float(x), 4) for x in refine_sigmas],
                    **_KW)
        refined = torch.empty_like(gen_clean)
        g = torch.Generator().manual_seed(int(seed) + int(upscale))               # 与统一前同口径:放大 +1、同尺寸 +0
        win_info = []
        t0 = time.monotonic()
        for k, w in enumerate(wins):                                               # 每窗一次去噪引擎,跑完即退
            pinned = refined[w.start - w.pinned:w.start] if w.pinned else None
            wst, wrows = R.window_state(full, w, gen_clean[w.start:w.end], pinned, audio, refine_sigmas,
                                        prep2.scheduler, prep2.audio_scheduler, prep2.keyframe_noise_aug, g)
            tw = time.monotonic()
            adaptive = None
            if refine_mode == "adaptive":
                adaptive = {"grid": (w.end - w.start, height // 16, width // 16),
                            "sigmas": [float(x) for x in adaptive_grid], "rtol": float(adaptive_rtol),
                            "atol": float(adaptive_atol), "first": 0.05}
            with _stage(H3DenoiseEngine(turbo=refine_mode == "lora", variant=variant)) as dn:   # adaptive 不挂 LoRA
                r = dn.infer(state=wst, scheduler=prep2.scheduler, audio_scheduler=prep2.audio_scheduler,
                             table=table, workflow=mode, workdir=workdir, steps=("denoise.denoise",),
                             adaptive=adaptive)
            nc = int(wst.get("num_condition_video_rows"))
            refined[w.start:w.end] = r["state"].get("latents")[nc:].reshape(w.end - w.start, rpf, -1).cpu()
            win_info.append({"window": k, "frames": [w.start, w.end], "pinned": w.pinned, "rows": wrows,
                             "s": round(time.monotonic() - tw, 1), "workers": r.get("workers")})
            logger.info("H3 修整窗口 %d/%d 完成:%s", k + 1, len(wins), win_info[-1], **_KW)
        state.values["latents"] = R.unpatchify(refined.reshape(-1, refined.shape[-1]), n_frames, height // 16,
                                               width // 16, big.shape[1], patch)
        _save_latents(width, height)
        timings["upscale_s"] = t_up
        timings["refine_s"] = round(time.monotonic() - t0, 1)

        # ④ 解码 + 落盘
        t0 = time.monotonic()
        with _stage(H3DecodeEngine()) as dec:
            result = dec.infer(state=state, workflow=mode, out_path=str(out))
        timings["decode_s"] = round(time.monotonic() - t0, 1)
        timings["total_s"] = round(time.monotonic() - t_all, 1)
        result.update(rows=rows, mode=mode, timings=timings, denoise_workers=workers,
                      pass1={"width": w1, "height": h1, "rows": rows1},
                      refine_sigmas=[round(float(x), 4) for x in refine_sigmas], windows=win_info)
        logger.info("H3 成片 %s(%s 帧,%.1f 秒)耗时 %s", result["video"], result["num_frames"], result["seconds"],
                    timings, **_KW)
        return result
