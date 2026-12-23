"""H3 解码阶段的重引擎(h3 专属环境,子进程):去噪后的潜变量 → 视频 + 立体声音轨,直接落盘。

按官方口径:视频 VAE fp32 权重 + 官方解码步骤自带的 fp16 autocast;**必须关梯度**(requires_grad=True 时 autocast
缓存每层权重的 fp16 副本,权重在显存里存两份 → 16G 卡 OOM)。三处必要改动(均不改计算):
  ① 解码完立刻把 VAE 权重移回 CPU,再做官方步骤里的像素还原——768p × 8 秒的 ``video.float()`` 一份就约 2.4G,
     乘/加/截断又各一份临时张量,权重还在卡上时放不下(实测 OOM);
  ② 视频、音频解码拆成两个子管线——官方"执行设备"按首个组件所在设备判定,VAE 回 CPU 后同一管线里的音频步会被判成 CPU。
  ③ 成片编码:官方 ``encode_video`` 写死 x264 缺省参数(CRF 23 / medium、不开放选项),1088p 上皮肤 / 石墙出现斑驳。
     改用 ``_encode_mp4``:容器、像素格式(yuv420p)、逐帧写入与官方相同,只把视频编码设为 CRF ``CRF`` / preset slow;
     音频直接调 diffusers 同一组写音频函数。依据(用户 10-04 定 CRF 14,主路线缺省样例 1920×1088×8 秒):
     对无损帧 PSNR 38.96 → 41.96 dB、约 4 → 15 Mbps;yuv420p 无损也只有 45.5 dB(色度采样不是主因)。
实测(768p × 8 秒,192 帧):185s,单卡峰值 12.82G。

**大画幅低显存路径**(输出张量 > ``LOWMEM_BYTES``,如 1536p):官方视频解码步骤把整段解码结果留在卡上再做 fp32 像素还原,
2688×1536×192 帧仅 fp16 结果就约 4.8G,加 VAE 权重 9.7G 放不下。改为同一套计算:VAE 逐时间片段解码(官方 ``_decode``
本就逐片段 + 相邻片段交叉淡化),每段结果即刻搬到 CPU,之后的淡化、拼接与像素还原(官方同一个 ``postprocess_video``)
都在 CPU 上按时间切片做。逐帧运算,切片不改变结果。
输出直接写盘(mp4 已封装音轨、wav、无损末帧 PNG——同镜头续接用无损末帧,mp4 解码帧会带 h264 误差逐段累积)。
"""
from __future__ import annotations

from typing import Any, Optional

from ...base import BaseModel


LOWMEM_BYTES = 3 * 2**30        # 输出 fp32 像素张量超过此值走低显存路径(768p × 8 秒 ≈ 2.4G 仍走官方步骤)
CRF = 14                        # 成片 x264 质量(用户 10-04 定;见模块说明 ③)


def _encode_mp4(frames: list, fps: int, path: str, audio: Any, sample_rate: int) -> None:
    """同官方 ``diffusers.utils.export_utils.encode_video``(libx264、yuv420p、逐帧编码、音频同一组 helper),
    只把视频编码参数从 x264 缺省改为 CRF ``CRF`` / preset slow;另加 faststart 便于边下边播。"""
    import numpy as np
    from diffusers.utils import export_utils as eu

    av = eu._import_av()
    w, h = frames[0].size
    container = av.open(path, mode="w", options={"movflags": "+faststart"})
    stream = container.add_stream("libx264", rate=int(fps))
    stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
    stream.options = {"crf": str(CRF), "preset": "slow"}
    audio_stream = eu._prepare_audio_stream(container, sample_rate) if audio is not None else None
    for im in frames:
        for packet in stream.encode(av.VideoFrame.from_ndarray(np.asarray(im.convert("RGB")), format="rgb24")):
            container.mux(packet)
    for packet in stream.encode():
        container.mux(packet)
    if audio is not None:
        eu._write_audio(container, audio_stream, audio, sample_rate, av)
    container.close()


def _decode_video_lowmem(pipe: Any, vae: Any, latents: Any, device: str) -> list:
    """官方 MiniMaxH3VideoDecodeStep 的同算式实现,解码结果逐片段落 CPU。返回 PIL 帧列表。"""
    import torch

    lm = torch.tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    ls = torch.tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    z = latents.to(device) * ls + lm
    orig = vae._decode_clip
    vae._decode_clip = lambda clip: orig(clip).cpu()
    try:
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            video = vae.decode(z, return_dict=False)[0]
    finally:
        del vae._decode_clip                                           # 还原实例方法
    del z
    vae.to("cpu")
    torch.cuda.empty_cache()
    mean = torch.tensor(pipe.pixel_mean).view(1, -1, 1, 1, 1)
    std = torch.tensor(pipe.pixel_std).view(1, -1, 1, 1, 1)
    frames: list = []
    for t in range(0, video.shape[2], 16):
        chunk = (video[:, :, t:t + 16].float() * std + mean).clamp(0, 1)
        frames += pipe.video_processor.postprocess_video(chunk, output_type="pil")[0]
    return frames


class H3DecodeEngine(BaseModel):
    """PipelineState(去噪后,CPU)→ 写出 ``<out>.mp4`` / ``<out>.wav`` / ``<out>_last.png``,返回路径与元数据。"""

    HEAVY_INFERENCE = True
    ENV = "h3"
    VRAM_GB = 13.5      # 视频 VAE fp32 约 10.4G + 解码激活;实测 768p×8s 峰值 12.82G(驱动 13.56G)
    MODEL_PARALLEL = True   # 双卡部署时本引擎按官方方式跨双卡解码,不可由批量层按卡复制

    def __init__(self) -> None:
        super().__init__()
        self.device = "cuda:0"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        from diffusers import AutoencoderKLMiniMaxH3, AutoencoderKLMiniMaxH3Audio

        from . import _common as C
        from ...base import hf_offline

        C.ensure_weights(need_vae=True)
        with hf_offline():
            vae = AutoencoderKLMiniMaxH3.from_pretrained(str(C.base_dir() / "vae")).requires_grad_(False).eval()
            audio_vae = AutoencoderKLMiniMaxH3Audio.from_pretrained(str(C.base_dir() / "audio_vae")) \
                .requires_grad_(False).eval()
        if not C.dual_gpu():        # 单卡官方方式(文档 Memory 节 12–16G 配方):视频 VAE 逐层卸载、不开流式
            import torch
            vae.enable_group_offload(onload_device=torch.device("cuda", 0), offload_device=torch.device("cpu"),
                                     offload_type="leaf_level")
        self.model = {"vae": vae, "audio_vae": audio_vae.to(self.device)}
        self._model_source = str(C.base_dir())

    def _infer_impl(self, state: Any, workflow: str, out_path: str) -> dict:
        import wave
        from pathlib import Path

        import torch

        from . import _common as C

        two = C.dual_gpu()          # 单卡:VAE 已挂逐层卸载,不手动挪卡(改动 ① 只用于双卡)
        vae = self.model["vae"].to(self.device) if two else self.model["vae"]
        orig = vae.decode

        def _decode_then_release(*args: Any, **kwargs: Any):         # 改动 ①
            out = orig(*args, **kwargs)
            vae.to("cpu")
            torch.cuda.empty_cache()
            return out

        if two:
            vae.decode = _decode_then_release
        try:
            C.state_to(state, self.device)
            pv = C.sub_pipeline(workflow, C.DECODE_VIDEO)                     # 改动 ②
            pv.update_components(vae=vae)
            lat = state.get("latents")
            _, _, t_lat, h_lat, w_lat = lat.shape
            out_bytes = 3 * (4 * (t_lat - 1) + 1) * h_lat * 16 * w_lat * 16 * 4
            if out_bytes > LOWMEM_BYTES:
                state.values["videos"] = [_decode_video_lowmem(pv, vae, lat, self.device)]
            else:
                state = pv(state=state)
            pa = C.sub_pipeline(workflow, C.DECODE_AUDIO)
            pa.update_components(audio_vae=self.model["audio_vae"])
            state = pa(state=state)
        finally:
            if two:
                del vae.decode                                               # 还原实例方法
                vae.to("cpu")
        frames, audio, sr = state.get("videos")[0], state.get("audio")[0], int(state.get("sampling_rate"))
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        mp4, wav, last = out.with_suffix(".mp4"), out.with_suffix(".wav"), out.with_name(out.stem + "_last.png")
        _encode_mp4(frames, C.FPS, str(mp4), audio, sr)                       # 改动 ③
        frames[-1].save(last)
        pcm = (audio.float().clamp(-1, 1) * 32767).round().to(torch.int16).cpu().numpy().T
        with wave.open(str(wav), "wb") as w:
            w.setnchannels(pcm.shape[1]); w.setsampwidth(2); w.setframerate(sr); w.writeframes(pcm.tobytes())
        w_, h_ = frames[0].size
        return {"video": str(mp4), "audio": str(wav), "last_frame": str(last), "width": w_, "height": h_,
                "num_frames": len(frames), "seconds": round(len(frames) / C.FPS, 3), "sample_rate": sr}
