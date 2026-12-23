"""H3 第二遍去噪(修整)的序列构造:放大后的干净潜变量 → 按窗口切好的去噪输入(PipelineState),再把结果拼回整段。

只构造输入、不跑模型(模型在 ``H3DenoiseEngine`` 里,每个窗口起一次、跑完即退)。全部用官方机制表达,
去噪循环本身一行不改:
- **修整起点**:生成行 = 官方 ``scale_noise(放大潜变量, t0, 噪声)``,调度器用 8 步 LoRA 官方 sigma 网格的末尾一段
  (LoRA 只蒸馏过这些时间步)。
- **音频锁定**:第一遍的音频整段作为"参考音频行"(官方 ref2va 的机制:时间步 1.0、循环从不写入),位置沿用生成音轨的时钟,
  所以视频修整时仍看得到配套的声音,音频原样保留。
- **窗口切块**(行数超容量时):窗口 = 整段目标布局里的行子集——文本行 + 全部音频行 + 本窗口的视频帧,
  **保留原绝对位置编码**(不是把窗口当一段新视频从 0 开始排)。上一窗口已修好的末尾若干帧作为本窗口的
  "条件视频行"钉住(官方关键帧锚点的机制:加噪到 t=0.999 后全程不写入),模型据此续写,窗口之间不做加权混合。
  窗口起点对齐视频 VAE 的片段边界(每 5 个潜变量帧一段:1 + 4×4 = 17 帧)。
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import torch

CLIP_LATENTS = 5            # 视频 VAE 一个片段 = 17 帧 = 5 个潜变量帧(时间旋转编码按 1,4,4,4,4 周期)


@dataclass(frozen=True)
class Window:
    start: int              # 本窗口生成的潜变量帧 [start, end)
    end: int
    pinned: int             # 钉住的前序帧数(取自上一窗口的修整结果)


def plan_windows(num_frames: int, rows_per_frame: int, fixed_rows: int, cap: int, overlap: int) -> list[Window]:
    """把 ``num_frames`` 个潜变量帧切成每窗 ≤ ``cap`` 行的窗口。``fixed_rows`` = 每窗都带的文本 + 音频 + 关键帧行。
    放得下就一窗(不钉帧);否则窗口数取最少、各窗帧数尽量均分,起点对齐片段边界。"""
    if fixed_rows + num_frames * rows_per_frame <= cap:
        return [Window(0, num_frames, 0)]
    per = (cap - fixed_rows) // rows_per_frame - overlap          # 后续窗口能生成的帧数(还要带 overlap 帧钉住)
    per = per // CLIP_LATENTS * CLIP_LATENTS
    if per < CLIP_LATENTS:
        raise ValueError(f"容量 {cap} 行放不下一个片段:固定行 {fixed_rows} + ({overlap} 钉住 + {CLIP_LATENTS}) × "
                         f"{rows_per_frame} 行/帧")
    n = -(-num_frames // per)
    while True:                                                    # 均分后向上对齐片段;对齐后放不下就多切一窗
        step = -(-(-(-num_frames // n)) // CLIP_LATENTS) * CLIP_LATENTS
        if step <= per:
            break
        n += 1
    bounds = list(range(0, num_frames, step)) + [num_frames]
    wins = [Window(a, b, 0 if a == 0 else min(overlap, a)) for a, b in zip(bounds, bounds[1:])]
    for w in wins:
        rows = fixed_rows + (w.end - w.start + w.pinned) * rows_per_frame
        if rows > cap:
            raise ValueError(f"窗口 {w} 为 {rows} 行,超过容量 {cap}(均分后仍放不下,调小 overlap 或扩容)")
    return wins


def video_rows(latents: torch.Tensor, patch_size) -> torch.Tensor:
    """``(1, C, T, H, W)`` → ``(T, 每帧行数, 行宽)``,与官方 patchify 同序(帧优先)。"""
    from diffusers.modular_pipelines.minimax_h3.before_denoise import patchify_video_latents

    t = latents.shape[2]
    return patchify_video_latents(latents.float(), patch_size).reshape(t, -1, latents.shape[1] * _prod(patch_size))


def unpatchify(rows: torch.Tensor, num_frames: int, height: int, width: int, channels: int, patch_size) -> torch.Tensor:
    """官方 AfterDenoise 的逆 patchify 原样照抄(帧优先、行优先)。"""
    pt, ph, pw = patch_size
    rows = rows.reshape(-1, num_frames // pt, height // ph, width // pw, channels, pt, ph, pw)
    return rows.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape(-1, channels, num_frames, height, width).contiguous()


def audio_rows(audio: torch.Tensor, audio_channels: int, width: int) -> torch.Tensor:
    """第一遍解包后的音频 ``(2, 32, N)`` → 通道优先的行 ``(2N, 32)``,与官方 prepare_latents 接收外部音频的写法一致。"""
    return audio.float().permute(0, 2, 1).reshape(-1, width)


def window_state(full: Any, win: Window, gen_clean: torch.Tensor, pinned_clean: torch.Tensor | None,
                 audio: torch.Tensor, sigmas: torch.Tensor, scheduler: Any, audio_scheduler: Any,
                 keyframe_noise_aug: float, generator: torch.Generator) -> tuple[Any, int]:
    """构造一个窗口的去噪输入。

    Args:
        full: 目标画布上官方准备步骤产出的整段 PipelineState(CPU;只取布局/文本嵌入/关键帧行,不改它)。
        gen_clean: 本窗口生成帧的放大干净潜变量行 ``(帧数, 每帧行数, 行宽)``。
        pinned_clean: 钉住帧的干净行(上一窗口修整结果),无则 None。
        audio: 第一遍的音频行 ``(2N, 32)``。
        sigmas: 修整用的 sigma 网格(官方网格末尾一段,含末尾 0);调度器就地设成它。
    Returns:
        ``(state, 本窗口序列行数)``;去噪后生成行在 ``state.latents[条件行数:]``。
    """
    st = copy.deepcopy(full)                       # deepcopy 才保留 kwargs_type 分组(denoiser_input_fields)
    v = st.values
    n_kf = int(v.get("num_condition_video_rows") or 0)
    vid, aud, txt = v["video_indices"], v["audio_indices"], v["text_indices"]
    rpf = gen_clean.shape[1]
    frame_pos = vid[n_kf:].reshape(-1, rpf)        # 生成视频行按帧分组的原序列位置

    kf_pos = vid[:n_kf]
    pin_pos = frame_pos[win.start - win.pinned:win.start].reshape(-1)
    gen_pos = frame_pos[win.start:win.end].reshape(-1)
    # 新序列按官方布局的段序排:[文本][条件视频:关键帧 + 钉住帧][音频][生成视频]
    old = torch.cat([txt, kf_pos, pin_pos, aud, gen_pos])
    nt, nc, na = txt.numel(), kf_pos.numel() + pin_pos.numel(), aud.numel()
    seq = old.numel()
    v["position_ids"] = v["position_ids"][old]
    v["token_tags"] = v["token_tags"][old]
    v["text_indices"] = torch.arange(nt)
    v["audio_indices"] = torch.arange(nt + nc, nt + nc + na)
    v["video_indices"] = torch.cat([torch.arange(nt, nt + nc), torch.arange(nt + nc + na, seq)])
    v["num_condition_video_rows"] = nc
    v["num_condition_audio_rows"] = na             # 全部音频 = 参考行:时间步 1.0、循环不写入

    width = gen_clean.shape[-1]
    parts = [v["latents"][:n_kf].float()]          # 官方已按 0.999 加噪好的关键帧行
    if pinned_clean is not None and pinned_clean.numel():
        pin = pinned_clean.reshape(-1, width)
        noise = torch.randn(pin.shape, generator=generator, dtype=torch.float32)
        parts.append(scheduler.scale_noise(pin, keyframe_noise_aug, noise))
    gen = gen_clean.reshape(-1, width)
    t0 = float(1.0 - sigmas[0])
    noise = torch.randn(gen.shape, generator=generator, dtype=torch.float32)
    parts.append(scheduler.scale_noise(gen, t0, noise))
    v["latents"] = torch.cat(parts)
    v["audio_latents"] = audio

    scheduler.set_timesteps(sigmas=sigmas)
    audio_scheduler.set_timesteps(sigmas=sigmas)   # 没有生成音频行,只为与视频步数对齐
    from diffusers.modular_pipelines.minimax_h3.before_denoise import MiniMaxH3SetTimestepsStep

    v["timesteps"], v["audio_timesteps"] = scheduler.timesteps, audio_scheduler.timesteps
    v["row_timestep_plan"] = [
        MiniMaxH3SetTimestepsStep.build_row_timesteps(
            v["video_indices"], v["audio_indices"], nc, na, nt, float(t), float(ta),
            max(float(t), keyframe_noise_aug), 1.0)
        for t, ta in zip(v["timesteps"], v["audio_timesteps"])
    ]
    return st, seq


def _prod(xs) -> int:
    p = 1
    for x in xs:
        p *= int(x)
    return p
