import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path
from typing import List, Optional, Union

from src.common import logger
from src.common.logger import finalize_console_refresh_line

from .base import BaseModel


def _prepend_dir_to_path(bin_dir: str) -> None:
    """若目录存在且含 ffmpeg，则将其 prepend 到 PATH（幂等）。"""
    p = Path(bin_dir)
    if not p.is_dir():
        return
    ffmpeg_exe = p / ("ffmpeg.exe" if os.name == "nt" else "ffmpeg")
    if not ffmpeg_exe.is_file():
        return
    current = os.environ.get("PATH", "")
    resolved = p.resolve()
    for part in current.split(os.pathsep):
        if not part.strip():
            continue
        try:
            if Path(part).resolve() == resolved:
                return
        except OSError:
            continue
    os.environ["PATH"] = str(resolved) + os.pathsep + current


def _ensure_ffmpeg_path() -> None:
    """若设置了 ``FFMPEG_BIN_DIR``，则加入 PATH；否则使用系统已有 PATH。"""
    d = os.environ.get("FFMPEG_BIN_DIR", "").strip()
    if d:
        _prepend_dir_to_path(d)


class FfmpegTool:
    """FFmpeg / FFprobe 工具（模型层，与管线 S02·S08–S11 对接）。

    GPU 编码器选择与 ``BaseModel._get_best_device`` 对齐。

    公开静态方法：``run``、``speed``（任意媒体调速）、``get_duration``。

    环境变量 ``FFMPEG_BIN_DIR``：含 ``ffmpeg`` / ``ffprobe`` 的目录；未设置则依赖系统 ``PATH``。

    ``run`` 默认使用日志管理器的单行刷新机制显示已运行秒数；``show_progress=False`` 可关闭。
    """

    _SPEED_MIN = 0.77  # 加速 23%
    _SPEED_MAX = 1.12  # 减速 12%
    _PROGRESS_REFRESH_SEC: float = 0.1

    @staticmethod
    def _nvenc_quality_args(encoder: str) -> list[str]:
        """为 NVENC 编码器注入统一质量控制参数。"""
        return ["-rc", "vbr", "-cq", "18"] if FfmpegTool._is_nvenc_encoder(encoder) else []

    @staticmethod
    def _safe_load_json(raw: str | None) -> dict:
        """安全解析 JSON 字符串，失败时返回空字典。"""
        if not raw:
            return {}
        try:
            data = json.loads(raw)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def run(
        ffmpeg_args: List[str],
        *,
        show_progress: bool = True,
        stall_timeout_sec: float = 120.0,
        retries: int = 2,
    ) -> dict:
        """执行 ffmpeg 命令，自动选择最优 GPU 设备。

        Args:
            ffmpeg_args:       ffmpeg 参数列表（不含前置 ``ffmpeg -y``）
            show_progress:     是否单行刷新计时
            stall_timeout_sec: 输出文件大小连续无增长超过此秒数则判定为停滞并 kill 重试
            retries:           停滞后最多重试次数（0 = 不重试）
        """
        _ensure_ffmpeg_path()
        tool = FfmpegTool()

        device = tool._get_best_device()
        out_path = tool._extract_output_path(ffmpeg_args)
        if out_path:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        enc_idx = tool._find_video_encoder_index(ffmpeg_args)

        cmd = ["ffmpeg", "-y"]
        if enc_idx is not None and device != "cpu" and tool._check_gpu_available():
            enc = ffmpeg_args[enc_idx]
            # 若调用方已显式指定 -gpu，不再重复注入（多卡并行路径使用此机制）
            if tool._is_nvenc_encoder(enc) and "-gpu" not in ffmpeg_args:
                gpu_idx = device.split(":")[-1] if ":" in device else "0"
                ffmpeg_args = (
                    ffmpeg_args[: enc_idx + 1] + ["-gpu", gpu_idx] + ffmpeg_args[enc_idx + 1 :]
                )
        refresh = max(0.0, float(FfmpegTool._PROGRESS_REFRESH_SEC)) if show_progress else 0.0
        if refresh > 0:
            cmd.extend(["-nostats", "-progress", "pipe:1"])
        cmd.extend(ffmpeg_args)

        progress_re = re.compile(r"(time=\S+.*?speed=\S+|frame=\s*\d+.*?speed=\S+)")

        for attempt in range(retries + 1):
            if out_path:
                Path(out_path).unlink(missing_ok=True)

            t0 = time.perf_counter()
            stop_evt = threading.Event()
            stall_detected = threading.Event()
            hb: threading.Thread | None = None
            stderr_chunks: list[str] = []
            stdout_chunks: list[str] = []
            progress_state = {"line": ""}

            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            _slot = f"ffmpeg_{id(proc)}"

            def _read_stderr_stream() -> None:
                if proc.stderr is None:
                    return
                pending = ""
                while True:
                    ch = proc.stderr.read(1)
                    if not ch:
                        break
                    stderr_chunks.append(ch)
                    if ch in ("\r", "\n"):
                        text = pending.strip()
                        pending = ""
                        if not text:
                            continue
                        if m := progress_re.search(text):
                            progress_state["line"] = m.group(1).strip()
                        elif "Error" in text or "failed" in text.lower():
                            progress_state["line"] = text
                        continue
                    pending += ch
                if pending.strip():
                    text = pending.strip()
                    if m := progress_re.search(text):
                        progress_state["line"] = m.group(1).strip()
                    elif "Error" in text or "failed" in text.lower():
                        progress_state["line"] = text

            stderr_reader = threading.Thread(target=_read_stderr_stream, daemon=True)
            stderr_reader.start()

            def _read_stdout_progress() -> None:
                if proc.stdout is None:
                    return
                while True:
                    raw_line = proc.stdout.readline()
                    if not raw_line:
                        break
                    stdout_chunks.append(raw_line)
                    line = raw_line.strip()
                    if not line or "=" not in line:
                        continue
                    key, _, val = line.partition("=")
                    if key == "out_time" and val and val != "N/A":
                        if "." in val:
                            base, frac = val.rsplit(".", 1)
                            val = f"{base}.{frac[:2]}"
                        progress_state["out_time"] = val
                    elif key == "speed" and val and val != "N/A":
                        progress_state["speed_val"] = val
                    elif key == "progress":
                        t = progress_state.get("out_time", "")
                        s = progress_state.get("speed_val", "")
                        parts = []
                        if t:
                            parts.append(f"time={t}")
                        if s:
                            parts.append(f"speed={s}")
                        if parts:
                            progress_state["line"] = "  ".join(parts)

            stdout_reader = threading.Thread(target=_read_stdout_progress, daemon=True)
            stdout_reader.start()

            def _progress_heartbeat() -> None:
                last_sz = -1
                last_sz_ts = time.perf_counter()
                while True:
                    if stop_evt.is_set():
                        break
                    elapsed = time.perf_counter() - t0
                    local_line = progress_state.get("line", "").strip()
                    size_part = ""
                    if out_path:
                        try:
                            sz = Path(out_path).stat().st_size
                            size_part = f" | {sz / 1_048_576:.2f} MB"
                            if sz != last_sz:
                                last_sz = sz
                                last_sz_ts = time.perf_counter()
                            elif stall_timeout_sec > 0 and last_sz >= 0:
                                idle = time.perf_counter() - last_sz_ts
                                if idle >= stall_timeout_sec:
                                    stall_detected.set()
                                    try:
                                        proc.kill()
                                    except Exception:
                                        pass
                                    break
                        except OSError:
                            pass
                    msg = f"进行中 {elapsed:8.1f} 秒{size_part}"
                    if local_line:
                        msg = f"{msg} | {local_line}"
                    try:
                        logger.info(
                            msg,
                            layer="MODEL",
                            component="FfmpegTool",
                            console_line_refresh=True,
                            console_refresh_slot=_slot,
                        )
                    except Exception:
                        pass
                    if stop_evt.wait(refresh):
                        break

            if refresh > 0:
                hb = threading.Thread(target=_progress_heartbeat, daemon=True)
                hb.start()

            try:
                return_code = proc.wait()
                stdout_reader.join(timeout=2.0)
                stderr_reader.join(timeout=2.0)
            finally:
                stop_evt.set()
                if hb is not None:
                    hb.join(timeout=2.0)

            if stall_detected.is_set():
                if out_path:
                    Path(out_path).unlink(missing_ok=True)
                if attempt < retries:
                    logger.warning(
                        "ffmpeg 停滞 %.0fs 无输出增长，kill 后第 %d/%d 次重试",
                        stall_timeout_sec, attempt + 1, retries,
                        layer="MODEL", component="FfmpegTool",
                    )
                    finalize_console_refresh_line(slot=_slot)
                    continue
                raise RuntimeError(f"ffmpeg 停滞重试 {retries} 次后放弃")

            break  # 正常完成，退出重试循环

        stdout_text = "".join(stdout_chunks)

        elapsed = time.perf_counter() - t0
        stderr_text = "".join(stderr_chunks)

        if return_code != 0:
            if refresh > 0:
                finalize_console_refresh_line(slot=_slot)
            raise RuntimeError(f"FFmpeg failed: {stderr_text or ''}")

        output_size = 0
        if out_path and Path(out_path).exists():
            output_size = Path(out_path).stat().st_size

        if refresh > 0:
            size_mb = output_size / 1_048_576
            out_dur = FfmpegTool.get_duration(out_path) if out_path else 0.0
            dur_str = f"  时长 {out_dur:.2f}s" if out_dur > 0 else ""
            logger.info(
                "执行完成，耗时 %.2f 秒  输出 %s  (%.2f MB)%s",
                elapsed,
                Path(out_path).name if out_path else "-",
                size_mb,
                dur_str,
                layer="MODEL",
                component="FfmpegTool",
                console_line_refresh=True,
                console_refresh_slot=_slot,
            )
            finalize_console_refresh_line(slot=_slot)

        merged = (stdout_text or "") + (stderr_text or "")
        parsed = tool._parse_output(merged)

        return {
            "output": out_path,
            "device": device,
            "duration": round(elapsed, 2),  # wall-clock，与 stderr 刷新行一致
            "size": output_size,
            "frames": parsed.get("frames"),
            "speed": parsed.get("speed"),
            "stdout": stdout_text or "",
            "stderr": stderr_text or "",
        }

    @staticmethod
    def speed(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        speed: Optional[float] = None,
        target_duration: Optional[float] = None,
    ) -> dict:
        """按倍率或目标时长调整音视频速度（自动识别音/视频/复合流）。

        音频轨 atempo 限制在 ``_SPEED_MIN``～``_SPEED_MAX``；视频 setpts 与音画同步分支按流类型处理。

        Args:
            input_path: 输入媒体路径
            output_path: 输出路径
            speed: 速度倍率（1.0=原速，>1 加速，<1 减速）；与 ``target_duration`` 二选一
            target_duration: 目标时长（秒），由当前时长反推倍率；与 ``speed`` 二选一
        """
        _ensure_ffmpeg_path()
        inp = Path(input_path)
        if not inp.exists():
            raise FileNotFoundError(f"Input file not found: {inp}")

        outp = Path(output_path)
        outp.parent.mkdir(parents=True, exist_ok=True)

        if target_duration is not None and target_duration > 0:
            rate = FfmpegTool.get_duration(inp) / target_duration
        elif speed is not None:
            rate = float(speed)
        else:
            rate = 1.0

        probe = subprocess.run(
            [
                "ffprobe",
                "-v",
                "quiet",
                "-print_format",
                "json",
                "-show_streams",
                str(inp),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        data = FfmpegTool._safe_load_json(probe.stdout)
        streams = data.get("streams", [])
        if not isinstance(streams, list):
            streams = []
        has_video = any(s.get("codec_type") == "video" for s in streams)
        has_audio = any(s.get("codec_type") == "audio" for s in streams)

        if has_video and has_audio:
            pts = round(1.0 / rate, 6)
            video_encoder = "h264_nvenc"
            return FfmpegTool.run(
                [
                    "-i",
                    str(inp),
                    "-filter_complex",
                    f"[0:v]setpts={pts}*PTS[v];[0:a]atempo={rate}[a]",
                    "-map",
                    "[v]",
                    "-map",
                    "[a]",
                    "-c:v",
                    video_encoder,
                    "-preset",
                    "fast",
                    *FfmpegTool._nvenc_quality_args(video_encoder),
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    str(outp),
                ]
            )
        if has_video:
            pts = round(1.0 / rate, 6)
            video_encoder = "h264_nvenc"
            return FfmpegTool.run(
                [
                    "-i",
                    str(inp),
                    "-vf",
                    f"setpts={pts}*PTS",
                    "-an",
                    "-c:v",
                    video_encoder,
                    "-preset",
                    "fast",
                    *FfmpegTool._nvenc_quality_args(video_encoder),
                    str(outp),
                ]
            )
        atempo = max(FfmpegTool._SPEED_MIN, min(FfmpegTool._SPEED_MAX, rate))
        return FfmpegTool.run(
            [
                "-i",
                str(inp),
                "-filter:a",
                f"atempo={atempo}",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                str(outp),
            ]
        )

    @staticmethod
    def compress(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        gpu_id: Optional[int] = None,
    ) -> dict:
        """GPU 重压缩：NVDEC 解码 → hevc_nvenc 编码，全程显存直通，无 CPU 回退。

        失败时直接抛出，由调用方决定是否保留原文件继续流程。

        Args:
            input_path:  源视频路径
            output_path: 压缩输出路径
            gpu_id:      固定到指定 GPU 单卡编码（不切分）。None 时：多卡自动对半双卡并行，
                         单卡走默认 GPU。两版视频并发压缩时各占一卡，传入 0/1 避免争抢。
        """
        inp = Path(input_path)
        if not inp.exists():
            raise FileNotFoundError(f"Input file not found: {inp}")

        if not FfmpegTool()._check_gpu_available():
            raise RuntimeError("hevc_nvenc 不可用，无法执行 GPU 压缩")

        # 未指定 GPU 且有多卡 → 对半切分双卡并行（单文件最快）
        if gpu_id is None and FfmpegTool._get_nvenc_gpu_count() >= 2:
            return FfmpegTool._compress_dual_gpu(inp, Path(output_path))

        # 单卡编码：gpu_id 指定则固定到该卡，否则默认 0
        idx = gpu_id if gpu_id is not None else 0
        return FfmpegTool.run(
            [
                "-hwaccel", "cuda", "-hwaccel_device", str(idx), "-hwaccel_output_format", "cuda",
                "-i", str(inp),
                "-c:v", "hevc_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "28",
                # -bf 0: 禁用 B 帧，消除负 DTS → edit list，与双卡路径行为一致；
                # +faststart: moov atom 前置，避免上传平台转码服务丢弃片头。
                "-g", "60", "-bf", "0", "-tag:v", "hvc1", "-gpu", str(idx),
                "-c:a", "copy", "-map_metadata", "0",
                "-movflags", "+faststart",
                str(output_path),
            ]
        )

    @staticmethod
    def fingerprint_break(
        input_path: Union[str, Path],
        output_path: Union[str, Path],
    ) -> dict:
        """【未接入主管线】GPU 指纹破坏转码备用方法。

        主管线两次 hevc_nvenc 重编码已足够破坏音频指纹，视觉指纹破坏目前未启用。
        如未来 Bilibili 出现重复视频检测问题，可在 S16 压缩之后调用此方法。

        scale_cuda -2px 单 pass 插值，所有像素改变，帧内容肉眼无差。
        单进程单 GPU，避免并发 CUDA filter graph 初始化冲突。失败直接抛出，无 CPU 回退。

        Args:
            input_path:  源视频路径
            output_path: 输出路径
        """
        inp = Path(input_path)
        if not inp.exists():
            raise FileNotFoundError(f"Input file not found: {inp}")

        if not FfmpegTool()._check_gpu_available():
            raise RuntimeError("hevc_nvenc 不可用，无法执行 GPU 指纹破坏转码")

        # scale_cuda -2px：单 pass 插值扰动所有像素，比双 pass 快一倍
        # 单进程单 GPU，避免并发 CUDA filter graph 初始化冲突
        return FfmpegTool.run(
            [
                "-hwaccel", "cuda", "-hwaccel_output_format", "cuda",
                "-i", str(inp),
                "-vf", "scale_cuda=w=iw-2:h=ih-2",
                "-c:v", "hevc_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "28",
                "-c:a", "copy", "-map_metadata", "0", str(output_path),
            ]
        )

    @staticmethod
    def get_duration(file_path: Union[str, Path], *, strict: bool = False) -> float:
        """获取媒体文件时长（秒）。

        Args:
            file_path: 目标媒体文件路径
            strict: True 时探测失败抛 ``RuntimeError``，False 时兼容旧行为返回 ``0.0``。
        """
        _ensure_ffmpeg_path()
        path = Path(file_path)
        if not path.exists():
            if strict:
                raise RuntimeError(f"ffprobe duration failed: file not found: {path}")
            return 0.0
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            if strict:
                raise RuntimeError(
                    f"ffprobe duration failed: returncode={result.returncode} stderr={result.stderr or ''}"
                )
            return 0.0
        data = FfmpegTool._safe_load_json(result.stdout)
        fmt = data.get("format", {})
        if not isinstance(fmt, dict):
            if strict:
                raise RuntimeError(f"ffprobe duration failed: invalid format payload for {path}")
            return 0.0
        raw = fmt.get("duration", 0)
        try:
            return float(raw)
        except (TypeError, ValueError):
            if strict:
                raise RuntimeError(f"ffprobe duration failed: invalid duration value={raw!r} file={path}")
            return 0.0

    @staticmethod
    def probe_video_stream(file_path: Union[str, Path]) -> dict:
        """返回第一个视频流的 ffprobe 信息字典；探测失败时返回空 dict。"""
        _ensure_ffmpeg_path()
        path = Path(file_path)
        if not path.exists():
            return {}
        result = subprocess.run(
            ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(path)],
            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=15,
        )
        if result.returncode != 0:
            return {}
        data = FfmpegTool._safe_load_json(result.stdout)
        return next((s for s in data.get("streams", []) if s.get("codec_type") == "video"), {})

    @staticmethod
    def has_encoder(name: str) -> bool:
        """检查 ffmpeg 是否支持指定编码器名称。"""
        _ensure_ffmpeg_path()
        try:
            result = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10,
            )
            return result.returncode == 0 and name in result.stdout
        except Exception:
            return False

    @staticmethod
    def popen(ffmpeg_args: List[str], **kwargs) -> subprocess.Popen:
        """创建 ffmpeg 子进程（Popen），自动解析路径。用于 rawvideo 流式管道场景。"""
        _ensure_ffmpeg_path()
        return subprocess.Popen(["ffmpeg"] + ffmpeg_args, **kwargs)

    @staticmethod
    def get_video_dimensions(file_path: Union[str, Path]) -> tuple[int, int]:
        """返回视频流的 (width, height)；探测失败时返回 (0, 0)。

        若视频流含 ``side_data`` 旋转元数据（如手机拍摄的 90°/270° 竖拍），
        会自动交换宽高以反映实际显示尺寸。
        """
        _ensure_ffmpeg_path()
        path = Path(file_path)
        if not path.exists():
            return (0, 0)
        result = subprocess.run(
            [
                "ffprobe", "-v", "quiet", "-print_format", "json",
                "-show_streams", "-select_streams", "v:0",
                str(path),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if result.returncode != 0:
            return (0, 0)
        data = FfmpegTool._safe_load_json(result.stdout)
        streams = data.get("streams") or []
        if not streams:
            return (0, 0)
        s = streams[0]
        try:
            w, h = int(s["width"]), int(s["height"])
        except (KeyError, TypeError, ValueError):
            return (0, 0)
        # 检查旋转元数据：手机竖拍常见 rotate=90/270，需交换宽高得到显示尺寸
        rotation = 0
        for sd in s.get("side_data_list") or []:
            if sd.get("side_data_type") == "Display Matrix":
                try:
                    rotation = abs(int(sd.get("rotation") or 0))
                except (TypeError, ValueError):
                    pass
        if rotation in (90, 270):
            w, h = h, w
        return (w, h)

    def _get_best_device(self) -> str:
        return BaseModel._get_best_device()

    def _extract_output_path(self, args: List[str]) -> str | None:
        if not args:
            return None
        last = args[-1]
        if last.startswith("-"):
            return None
        return last

    @staticmethod
    def _get_nvenc_gpu_count() -> int:
        """返回系统中可用于 NVENC 编码的 NVIDIA GPU 数量。"""
        _smi_candidates = [
            "nvidia-smi",
            "/usr/lib/wsl/lib/nvidia-smi",  # WSL2 常见路径
            "/usr/local/cuda/bin/nvidia-smi",
        ]
        for smi in _smi_candidates:
            try:
                result = subprocess.run(
                    [smi, "-L"],
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                )
                if result.returncode != 0:
                    continue
                count = sum(1 for l in result.stdout.splitlines() if l.strip().startswith("GPU"))
                if count > 0:
                    return count
            except FileNotFoundError:
                continue
        return 1

    @staticmethod
    def _compress_dual_gpu(inp: Path, output_path: Path) -> dict:
        """对半切分视频，两张 GPU 并行 hevc_nvenc 编码，stream copy concat 合并。"""
        import time as _time
        duration = FfmpegTool.get_duration(inp, strict=True)
        mid = duration / 2.0

        logger.info(
            "双卡并行压缩 总时长 %.1fs 分割点 %.1fs  GPU0=[0, %.1fs)  GPU1=[%.1fs, end)",
            duration, mid, mid, mid,
            layer="MODEL", component="FfmpegTool",
        )

        stem = output_path.stem
        tmp0 = output_path.parent / f"{stem}._part0.mp4"
        tmp1 = output_path.parent / f"{stem}._part1.mp4"
        concat_txt = output_path.parent / f"{stem}._concat.txt"

        results: list[dict | None] = [None, None]
        errors: list[BaseException | None] = [None, None]
        t_start = _time.perf_counter()

        # -bf 0 禁用 B 帧，确保 DTS==PTS，避免 stream copy concat 后出现时间戳跳变
        _codec = ["-c:v", "hevc_nvenc", "-preset", "p3", "-rc", "vbr", "-cq", "28", "-g", "60", "-bf", "0", "-tag:v", "hvc1"]
        # NVDEC 解码 → 帧留显存 → NVENC 编码，全程 GPU 直通，无 CPU 往返
        def _hwaccel(gpu_idx: int) -> list[str]:
            return ["-hwaccel", "cuda", "-hwaccel_device", str(gpu_idx), "-hwaccel_output_format", "cuda"]

        def _encode(idx: int, pre_input: list[str], post_input: list[str], out: Path) -> None:
            try:
                t0 = _time.perf_counter()
                result = FfmpegTool.run(
                    pre_input
                    + ["-i", str(inp)]
                    + post_input
                    + _codec
                    + ["-gpu", str(idx), "-c:a", "copy", "-map_metadata", "0", str(out)],
                )
                elapsed = _time.perf_counter() - t0
                size_mb = out.stat().st_size / 1_048_576 if out.exists() else 0
                logger.info(
                    "GPU%d 编码完成 耗时 %.1fs  输出 %.1f MB",
                    idx, elapsed, size_mb,
                    layer="MODEL", component="FfmpegTool",
                )
                results[idx] = result
            except BaseException as exc:
                errors[idx] = exc

        t0_thread = threading.Thread(
            target=_encode, args=(0, _hwaccel(0), ["-t", f"{mid:.3f}"], tmp0), daemon=True
        )
        t1_thread = threading.Thread(
            target=_encode, args=(1, ["-ss", f"{mid:.3f}"] + _hwaccel(1), [], tmp1), daemon=True
        )
        t0_thread.start()
        t1_thread.start()
        t0_thread.join()
        t1_thread.join()

        if errors[0] or errors[1]:
            for tmp in (tmp0, tmp1):
                tmp.unlink(missing_ok=True)
            raise (errors[0] or errors[1])  # type: ignore[misc]

        logger.info(
            "双卡编码均完成，合并两段 stream copy...",
            layer="MODEL", component="FfmpegTool",
        )
        concat_txt.write_text(
            f"file '{tmp0.resolve().as_posix()}'\nfile '{tmp1.resolve().as_posix()}'\n",
            encoding="utf-8",
        )
        try:
            FfmpegTool.run([
                "-f", "concat", "-safe", "0", "-i", str(concat_txt.resolve()),
                "-c:v", "copy", "-c:a", "copy",
                # moov atom 前置，确保平台转码服务读文件头时能定位到完整时间轴
                "-movflags", "+faststart",
                str(output_path.resolve()),
            ], show_progress=False)
        finally:
            concat_txt.unlink(missing_ok=True)
            tmp0.unlink(missing_ok=True)
            tmp1.unlink(missing_ok=True)

        total = _time.perf_counter() - t_start
        out_mb = output_path.stat().st_size / 1_048_576 if output_path.exists() else 0
        logger.info(
            "双卡压缩完成 总耗时 %.1fs  最终输出 %.1f MB",
            total, out_mb,
            layer="MODEL", component="FfmpegTool",
        )
        return results[0] or {}

    def _check_gpu_available(self) -> bool:
        _ensure_ffmpeg_path()
        result = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        out = result.stdout or ""
        return "h264_nvenc" in out or "hevc_nvenc" in out

    @staticmethod
    def _is_nvenc_encoder(encoder: str) -> bool:
        return encoder in ["h264_nvenc", "hevc_nvenc", "h265_nvenc"]

    def _find_video_encoder_index(self, args: List[str]) -> int | None:
        for i, arg in enumerate(args):
            if arg == "-c:v" and i + 1 < len(args):
                val = args[i + 1]
                if val not in ["copy", "none"]:
                    return i + 1
        return None

    def _parse_output(self, output: str) -> dict:
        info: dict = {}
        if m := re.search(r"Lsize=\s*(\d+)", output):
            info["size"] = int(m.group(1))
        if m := re.search(r"frame=\s*(\d+)", output):
            info["frames"] = int(m.group(1))
        if m := re.search(r"speed=(\d+\.\d+)x", output):
            info["speed"] = float(m.group(1))
        return info
