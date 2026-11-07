"""高层媒体操作工具集。
(自 src/engines/ffmpeg_tools.py 移植,仅换 import。)

封装主管线中所有独立的 ffmpeg 操作，全部为静态方法，无实例状态。
底层统一调用 FfmpegTool.run()；此类只负责命令构建和输出解析。

与 FfmpegTool 的分工：
  FfmpegTool  — 进程管理、GPU 选择、重试、进度刷新（低层）
  FfmpegTools — 具名媒体操作，带语义参数和返回值（高层）
"""

from __future__ import annotations

import os
import math
import re
import tempfile
from pathlib import Path
from typing import Union

from .ffmpeg_tool import FfmpegTool, resolve_output_format


class FfmpegTools:

    @staticmethod
    def _fmt(output, output_format, default):
        """C4：物理文件无扩展名，输出格式由文件对象显式给出；后缀按 ffmpeg 名称映射。"""
        return resolve_output_format(output, output_format, default)

    # ── 音频提取 ──────────────────────────────────────────────────────────

    @staticmethod
    def extract_audio(
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        output_format: str | None = None,
    ) -> dict:
        """从视频中提取 PCM 音频（stereo 44100 Hz pcm_s16le）。

        C4：物理文件名没有扩展名，输出格式必须由文件对象显式给出（缺省按路径后缀）。
        """
        fmt = output_format or (Path(str(output_path)).suffix.lstrip(".").lower() or "wav")
        return FfmpegTool.run([
            "-i", str(video_path),
            "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2",
            "-f", fmt, str(output_path),
        ])

    # ── 音频分析 ──────────────────────────────────────────────────────────

    @staticmethod
    def measure_volume(path: Union[str, Path]) -> float:
        """测量音频文件的平均 RMS 电平（dBFS）。失败时返回 -30.0。"""
        result = FfmpegTool.run(
            ["-i", str(path), "-af", "volumedetect", "-f", "null", "-"],        )
        m = re.search(
            r"mean_volume:\s*([-\d.]+)\s*dB",
            result["stdout"] + result["stderr"],
        )
        return float(m.group(1)) if m else -30.0

    @staticmethod
    def measure_loudness_lufs(path: Union[str, Path]) -> float:
        """测量音频的 EBU R128 积分响度（LUFS，带静音门控）。失败/全静音时返回 -70.0。

        用 loudnorm 的 print_format=json 单遍测量，比 RMS 更贴近人耳感知，
        且自动门控掉静音段，适合人声轨（含大量停顿）与配音总线的对齐比较。
        """
        result = FfmpegTool.run(
            ["-i", str(path), "-af", "loudnorm=print_format=json", "-f", "null", "-"],        )
        merged = result["stdout"] + result["stderr"]
        m = re.search(r'"input_i"\s*:\s*"?(-?[\d.]+|-?inf)"?', merged)
        if not m:
            return -70.0
        val = m.group(1)
        try:
            f = float(val)
        except ValueError:
            return -70.0
        return f if f > -70.0 else -70.0

    # ── 音频混合 ──────────────────────────────────────────────────────────

    @staticmethod
    def mix_stems(
        stem_paths: list[Path],
        output_path: Union[str, Path],
        output_format: str | None = None,
    ) -> dict:
        """将多个音频 stem（drums/bass/other）混合为单声道背景轨（pcm_s16le）。"""
        inputs: list[str] = []
        for p in stem_paths:
            inputs += ["-i", str(p)]
        n = len(stem_paths)
        labels = "".join(f"[{i}:a]" for i in range(n))
        fmt = FfmpegTools._fmt(output_path, output_format, "wav")
        return FfmpegTool.run([
            *inputs,
            "-filter_complex",
            f"{labels}amix=inputs={n}:normalize=0[mix];"
            "[mix]alimiter=level_in=1:level_out=1:limit=0.95:attack=5:release=50[out]",
            "-map", "[out]",
            "-acodec", "pcm_s16le",
            "-f", fmt,
            str(output_path),
        ])

    @staticmethod
    def mix_audio(
        inputs: list[Path],
        filter_complex: str,
        output_path: Union[str, Path],
        *,
        output_format: str | None = None,
        progress_key: str = "",
        progress_total: float = 0.0,
    ) -> dict:
        """按预构建的 filter_complex 混合多路音频（BGM + TTS）。

        filter_complex 可能超过命令行长度上限，改用 -filter_complex_script 写临时文件传入。
        progress_key/progress_total:非空则发临时进度(SSE),供前端渲染这条长混音的进度条。
        """
        input_args: list[str] = []
        for p in inputs:
            input_args += ["-i", str(p)]
        fd, script_path = tempfile.mkstemp(suffix=".txt", prefix="gcp_fc_")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(filter_complex)
            return FfmpegTool.run([
                *input_args,
                "-filter_complex_script", script_path,
                "-map", "[out]",
                "-acodec", "pcm_s16le",
                "-f", FfmpegTools._fmt(output_path, output_format, "wav"),
                str(output_path),
            ], progress_key=progress_key, progress_total=progress_total)
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

    @staticmethod
    def concat_audio_segments(
        chunks: list[Path],
        output_path: Union[str, Path],
        *,
        output_format: str | None = None,
        progress_key: str = "",
        progress_total: float = 0.0,
    ) -> dict:
        """将多个音频片段拼接为一条完整音轨（pcm_s16le）。段间插入静音避免拼接缝突变。
        progress_key/progress_total:非空则发临时进度(SSE)。"""
        inputs: list[str] = []
        for c in chunks:
            inputs += ["-i", str(c)]
        n = len(chunks)
        labels  = "".join(f"[{i}:a]" for i in range(n))
        concat  = f"{labels}concat=n={n}:v=0:a=1[out]"
        return FfmpegTool.run([
            *inputs,
            "-filter_complex", concat,
            "-map", "[out]",
            "-acodec", "pcm_s16le",
            "-f", FfmpegTools._fmt(output_path, output_format, "wav"),
            str(output_path),
        ], progress_key=progress_key, progress_total=progress_total)

    # ── 音频格式转换 ──────────────────────────────────────────────────────

    @staticmethod
    def convert_audio(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        output_format: str | None = None,
    ) -> dict:
        """将任意音频转为管线标准格式（pcm_s16le）。"""
        return FfmpegTool.run([
            "-i", str(input_path),
            "-acodec", "pcm_s16le",
            "-f", FfmpegTools._fmt(output_path, output_format, "wav"),
            str(output_path),
        ])

    # ── 说话人参考片段 ─────────────────────────────────────────────────────

    @staticmethod
    def extract_audio_segment(
        source: Union[str, Path],
        output: Union[str, Path],
        span: tuple[float, float],
        *,
        output_format: str | None = None,
        denoise: bool = False,
    ) -> dict:
        """从音频中截取 span=(start, end) 区间，可选去噪（pcm_s16le 输出）。静音判定不在这里(engines ``pause_detect``)。"""
        start, end = span
        af_parts: list[str] = []
        if denoise:
            af_parts.append("anlmdn=s=7:p=0.002:r=0.002:m=15")
        cmd: list[str] = ["-i", str(source), "-ss", str(start), "-to", str(end)]
        if af_parts:
            cmd += ["-af", ",".join(af_parts)]
        cmd += ["-acodec", "pcm_s16le", "-f", FfmpegTools._fmt(output, output_format, "wav"), str(output)]
        return FfmpegTool.run(cmd)

    # ── 视频归一化 ────────────────────────────────────────────────────────

    # 10-bit 判据:pix_fmt 含 10le/10be/p010,或 bits_per_raw_sample>8。
    _HDR_TRANSFERS = {"smpte2084", "arib-std-b67"}   # PQ / HLG
    _HDR_PRIMARIES = {"bt2020"}

    @staticmethod
    def normalize_source_to_sdr8(
        source: Union[str, Path],
        output: Union[str, Path],
        *,
        gpu: int | None = None,
        output_format: str | None = None,
    ) -> Path:
        """把源视频归一化成 **8-bit SDR(yuv420p / bt709)H.264**,供下游 h264_nvenc 全链安全。

        起因:YouTube 对 HDR/高画质发 **10-bit 源**(如 VP9 Profile 2 ``yuv420p10le``,bt2020+PQ/HLG)。
        **h264_nvenc 在任何 N 卡上都不支持 10-bit 编码**——10-bit 源直送必崩(``10 bit encode not
        supported`` → 0 字节输出)。管线所有视频编码点走 h264_nvenc,故在入库处一次性归一化,下游 S07/
        S13/RIFE 全部吃干净 8-bit 源。

        判定与处理(探测第一视频流的 pix_fmt/color_transfer/color_primaries):
        - **8-bit SDR**(BT.709 或色彩声明不完整):**原样返回 source,不转码**。
        - **色彩信息完整且矩阵非 BT.709 的 SDR**:zscale 转换到 BT.709，避免普通段与 RIFE 段混合矩阵。
        - **10-bit HDR**(bt2020 或 PQ/HLG):zscale 线性化 → ``tonemap`` HDR→SDR → 回 bt709 → 8-bit。
        - **10-bit SDR**(bt709 10-bit,无 HDR 传递):仅 ``format=yuv420p`` 降 8-bit(无需色调映射)。

        音频 stream copy 保留。``output`` 已存在且非空 → 视为已归一化,跳过(续跑幂等)。
        """
        source = Path(source)
        st = FfmpegTool.probe_video_stream(source)
        pix = str(st.get("pix_fmt") or "").lower()
        bits = str(st.get("bits_per_raw_sample") or "").strip()
        transfer = str(st.get("color_transfer") or "").lower()
        primaries = str(st.get("color_primaries") or "").lower()
        space = str(st.get("color_space") or "").lower()

        is_10bit = ("10le" in pix or "10be" in pix or "p010" in pix or "12le" in pix
                    or (bits.isdigit() and int(bits) > 8))
        is_hdr = (transfer in FfmpegTools._HDR_TRANSFERS
                  or primaries in FfmpegTools._HDR_PRIMARIES
                  or space.startswith("bt2020"))
        # 只转换明确已知的源色彩，不从分辨率猜测原色/传递函数，也不只覆盖元数据标签。
        unknown = {"", "unknown", "unspecified", "reserved"}
        needs_sdr_color = (not is_hdr and space not in unknown | {"bt709"}
                           and primaries not in unknown and transfer not in unknown)

        if not is_10bit and not is_hdr and not needs_sdr_color:
            return source

        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        if output.exists() and output.stat().st_size > 0:  # 续跑幂等:已归一化则跳过
            return output

        if is_hdr:                                       # HDR→SDR:线性化→tonemap→bt709→8-bit
            vf = ("zscale=t=linear:npl=100,tonemap=hable,"
                  "zscale=t=bt709:m=bt709:p=bt709:r=tv,format=yuv420p")
        elif needs_sdr_color:
            vf = "zscale=t=bt709:m=bt709:p=bt709:r=tv,format=yuv420p"
        else:                                            # 10-bit SDR:仅降 8-bit
            vf = "format=yuv420p"
        args = ["-hwaccel", "cuda"]
        if gpu is not None and gpu >= 0:
            args += ["-hwaccel_device", str(gpu)]
        args += ["-i", str(source), "-vf", vf,
                 "-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "18"]
        if gpu is not None and gpu >= 0:
            args += ["-gpu", str(gpu)]
        args += ["-c:a", "copy", "-f", FfmpegTools._fmt(output, output_format, "mp4"), str(output)]
        FfmpegTool.run(args)
        return output

    # ── 视频片段操作 ──────────────────────────────────────────────────────

    @staticmethod
    def extract_video_slice(
        source: Union[str, Path],
        output: Union[str, Path],
        span: tuple[float, float],
        *,
        reencode: bool = False,
        output_format: str | None = None,
    ) -> None:
        """截取视频片段 span=(start, end)，仅视频流（无音轨）。

        reencode=False: stream copy（快，保留原编码）
        reencode=True:  h264_nvenc 重编码 + 严格 CFR（用于需要帧精确对齐的场景）
        """
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        start = max(0.0, span[0])
        end   = max(start, span[1])
        duration = end - start
        if duration <= 0:
            raise ValueError(f"extract_video_slice: 无效区间 start={start} end={end}")
        if reencode:
            # 严格 CFR:仅 setpts 的 nvenc 输出**非严格 CFR**——会出现"幽灵包"(nb_frames 比实际
            # 解码帧多 1、但时长只算解码帧)。concat 是 copy 拼包,幽灵包**同号累加**,上百段后
            # 合并视频整体偏短、画面领先配音数秒(单段不可见,数百段才显)。叠加 fps 重采样到源
            # 帧率 + -fps_mode cfr,令每段 帧数=时长×fps 精确一致,拼接零累计漂移。
            rate = str(FfmpegTool.probe_video_stream(source).get("r_frame_rate") or "").strip()
            vf = "setpts=PTS-STARTPTS"
            if "/" in rate and rate.split("/")[0] not in ("", "0"):
                vf += f",fps={rate}"
            FfmpegTool.run([
                "-hwaccel", "cuda",
                "-ss", str(start),
                "-i", str(source),
                "-t", str(duration),
                "-an",
                "-vf", vf,
                "-fps_mode", "cfr",
                "-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "18",
                "-f", FfmpegTools._fmt(output, output_format, "mp4"),
                str(output),
            ])
        else:
            FfmpegTool.run([
                "-ss", str(start),
                "-i", str(source),
                "-t", str(duration),
                "-an", "-c:v", "copy",
                "-f", FfmpegTools._fmt(output, output_format, "mp4"),
                str(output),
            ])

    @staticmethod
    def extract_video_speed_segment(
        source: Union[str, Path],
        output: Union[str, Path],
        span: tuple[float, float],
        speed: float,
        *,
        fps: float | None = None,
        frames: int | None = None,
        gpu: int | None = None,
        output_format: str | None = None,
    ) -> dict:
        """截取视频片段并精确调速（setpts 变换 + h264_nvenc 重编码，无音轨）。

        speed > 1: 加速（输出变短）；speed < 1: 减速（输出变长）。输出时长 = (end - start) / speed。
        ``fps`` 非空则强制 CFR@fps（-r/-fps_mode cfr），供多段 concat 帧率一致。
        ``frames`` 非空则 ``-frames:v`` 强制**精确输出帧数**（CFR 常溢出 1 帧,截到精确值）——
        配纯数学帧网格用:每段帧数确定 → 无累积漂移 → 各段互相独立 → 可并行编码。
        ``gpu`` 非空则把 NVDEC 解码(``-hwaccel_device``)+ NVENC 编码(``-gpu``)钉到该卡——
        多段并行时轮转分卡,两张卡的编解码器都吃满(单卡 nvenc 会话数有限,分卡近似线性提速)。

        注：``-ss/-t`` 置于 ``-i`` **之前** = 限定**输入**读取区间（读满源段再 setpts 拉伸）;
        若置于 ``-i`` 之后会当**输出**时长上限，把减速拉长的段截回源长 → 时长错、拼接漂移。
        """
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        start = max(0.0, span[0])
        end   = max(start, span[1])
        duration = end - start
        if duration <= 0:
            raise ValueError(f"extract_video_speed_segment: 无效区间 start={start} end={end}")
        pts_factor = f"{1.0 / speed:.8f}"
        vf = f"setpts={pts_factor}*(PTS-STARTPTS)"
        args = ["-hwaccel", "cuda"]
        if gpu is not None and gpu >= 0:
            args += ["-hwaccel_device", str(gpu)]        # NVDEC 解码钉卡
        args += ["-ss", str(start), "-t", str(duration), "-i", str(source), "-an"]
        if frames:
            # 精确 N 帧配方:滤镜内 fps CFR(比 -r 确定)→ tpad 克隆末帧补欠(CFR 偶欠 1 帧,
            # -frames:v 只截不补)→ -frames:v 截到恰好 N。三者合力保证**恰好 N 帧**,零累积漂移。
            rate = fps or 30.0
            vf += f",fps={rate},tpad=stop_mode=clone:stop_duration=2"
            args += ["-vf", vf, "-frames:v", str(int(frames))]
        else:
            args += ["-vf", vf]
            if fps:
                args += ["-r", f"{fps}", "-fps_mode", "cfr"]
        args += ["-c:v", "h264_nvenc", "-preset", "fast", "-rc", "vbr", "-cq", "18"]
        if gpu is not None and gpu >= 0:
            args += ["-gpu", str(gpu)]                   # NVENC 编码钉卡
        args += ["-f", FfmpegTools._fmt(output, output_format, "mp4"), str(output)]
        return FfmpegTool.run(args)

    @staticmethod
    def concat_videos(
        concat_list_path: Union[str, Path],
        output_path: Union[str, Path],
        *,
        output_format: str | None = None,
        progress_key: str = "",
        progress_total: float = 0.0,
    ) -> dict:
        """通过 concat demuxer 无损拼接视频片段列表（stream copy）。
        progress_key/progress_total:非空则发临时进度(SSE)。"""
        return FfmpegTool.run([
            "-fflags", "+genpts",
            "-f", "concat", "-safe", "0",
            "-i", str(concat_list_path),
            "-c:v", "copy",
            "-f", FfmpegTools._fmt(output_path, output_format, "mp4"),
            str(output_path),
        ], progress_key=progress_key, progress_total=progress_total)

    @staticmethod
    def mux_video_audio(
        video_path: Union[str, Path],
        audio_path: Union[str, Path],
        output_path: Union[str, Path],
        *,
        output_format: str | None = None,
        progress_key: str = "",
        progress_total: float = 0.0,
    ) -> dict:
        """将视频轨与音频轨合流（视频 stream copy，音频编码为 AAC 192k）。

        音频补静音并以探测的视频时长结束，保留完整片尾。
        progress_key/progress_total:非空则发临时进度(SSE)。
        """
        # Infinite apad + -shortest can stall when stream-copy reaches video EOF.
        # Use the media duration (not progress_total) to bound both filter and mux.
        duration = FfmpegTool.get_duration(video_path, strict=True)
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError(f"Invalid video duration for mux: {duration!r}")
        end = format(duration, ".9f")
        return FfmpegTool.run([
            "-i", str(video_path),
            "-i", str(audio_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
            "-map", "0:v:0", "-map", "1:a:0",
            "-af", f"apad=whole_dur={end}",
            "-t", end,
            "-movflags", "+faststart",
            "-f", FfmpegTools._fmt(output_path, output_format, "mp4"),
            str(output_path),
        ], progress_key=progress_key, progress_total=progress_total)

    @staticmethod
    def stream_copy(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        output_format: str | None = None,
    ) -> dict:
        """直通复制，不重新编码（用于容器重封装或快速复制）。"""
        return FfmpegTool.run([
            "-y", "-i", str(input_path),
            "-c", "copy",
            "-f", FfmpegTools._fmt(output_path, output_format, "mp4"),
            str(output_path),
        ])

    # ── TTS 时长对齐 ─────────────────────────────────────────────────────

    @staticmethod
    def fit_audio_duration(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        target_duration: float,
        output_format: str | None = None,
    ) -> dict:
        """将音频精确拉伸/压缩至目标时长（采样点级精确）。

        使用 rubberband 做高质量变速（保音高、保瞬态），适合人声和音乐。
        变速后追加 apad + atrim 将输出钳制到精确的 target_samples 个采样点。
        """
        import soundfile as sf

        info = sf.info(str(input_path))
        src_samples: int    = info.frames
        sr: int             = info.samplerate
        target_samples: int = round(target_duration * sr)

        if target_samples <= 0:
            raise ValueError(f"fit_audio_duration: target_duration={target_duration} 无效")
        if src_samples <= 0:
            raise ValueError(f"fit_audio_duration: 输入文件为空 {input_path}")

        ratio = src_samples / target_samples
        # rubberband tempo 范围 [0.01, 100]，超出则说明输入/目标时长比例极端，提前报错
        if not (0.01 <= ratio <= 100.0):
            raise ValueError(
                f"fit_audio_duration: tempo={ratio:.6f} 超出 rubberband 范围 "
                f"src={src_samples} target={target_samples} input={input_path}"
            )
        af = (
            f"rubberband=tempo={ratio:.8f}:pitch=1.0"
            f":transients=crisp:detector=compound:phase=independent"
            f":window=standard:channels=apart"
            f",apad=whole_len={target_samples}"
            f",atrim=end_sample={target_samples}"
        )

        return FfmpegTool.run([
            "-i", str(input_path),
            "-af", af,
            "-acodec", "pcm_s16le",
            "-f", FfmpegTools._fmt(output_path, output_format, "wav"),
            str(output_path),
        ])

    # ── 图像/封面 ──────────────────────────────────────────────────────────

    @staticmethod
    def convert_image(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        output_format: str | None = None,
    ) -> dict:
        """将任意格式图片（webp/avif 等）转为标准 JPEG。"""
        return FfmpegTool.run([
            "-y", "-i", str(input_path),
            "-frames:v", "1", "-q:v", "2",
            "-f", FfmpegTools._fmt(output_path, output_format, "mjpeg"),
            str(output_path),
        ])

    @staticmethod
    def screenshot(
        video_path: Union[str, Path],
        output_path: Union[str, Path],
        *,
        seek: float = 0.0,
        output_format: str | None = None,
    ) -> dict:
        """从视频中截取单帧图像（JPEG，quality=2）。"""
        return FfmpegTool.run([
            "-ss", f"{seek:.3f}",
            "-i", str(video_path),
            "-frames:v", "1", "-q:v", "2",
            "-f", FfmpegTools._fmt(output_path, output_format, "mjpeg"),
            str(output_path),
        ])

    @staticmethod
    def crop_image_to_size(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        width: int,
        height: int,
        output_format: str | None = None,
    ) -> dict:
        """把图片**居中裁切到目标宽高比**再缩放到恰好 ``width×height``(JPEG)。用于封面直通模式:
        原封面不上引擎、直接按各发布比例裁切。``increase`` 先把短边放大到覆盖目标框、再居中裁——
        无黑边、无拉伸变形(超出部分对称裁掉)。"""
        vf = (f"scale={width}:{height}:force_original_aspect_ratio=increase,"
              f"crop={width}:{height}")
        return FfmpegTool.run([
            "-y", "-i", str(input_path),
            "-vf", vf, "-frames:v", "1", "-q:v", "2",
            "-f", FfmpegTools._fmt(output_path, output_format, "mjpeg"),
            str(output_path),
        ])
