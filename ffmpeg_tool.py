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
    def run(ffmpeg_args: List[str], *, show_progress: bool = True) -> dict:
        """执行 ffmpeg 命令，自动选择最优 GPU 设备。

        Args:
            ffmpeg_args: ffmpeg 参数列表（不含前置 ``ffmpeg -y``）
            show_progress: 是否单行刷新计时（与日志控制台格式一致）

        Returns:
            output, device, duration, size, frames, speed（解析自 stderr/stdout 时可能有）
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
            if tool._is_nvenc_encoder(enc):
                gpu_idx = device.split(":")[-1] if ":" in device else "0"
                ffmpeg_args = (
                    ffmpeg_args[: enc_idx + 1] + ["-gpu", gpu_idx] + ffmpeg_args[enc_idx + 1 :]
                )
        refresh = max(0.0, float(FfmpegTool._PROGRESS_REFRESH_SEC)) if show_progress else 0.0
        if refresh > 0:
            cmd.extend(["-nostats", "-progress", "pipe:1"])
        cmd.extend(ffmpeg_args)

        # 记录实际执行命令，便于诊断慢查询和编码器选择
        _cmd_summary = " ".join(cmd[:20]) + (" ..." if len(cmd) > 20 else "")
        # logger.info("exec: %s", _cmd_summary, layer="MODEL", component="FfmpegTool")

        t0 = time.perf_counter()
        stop_evt = threading.Event()
        hb: threading.Thread | None = None
        stderr_chunks: list[str] = []
        stdout_chunks: list[str] = []
        progress_state = {"line": ""}
        progress_re = re.compile(r"(time=\S+.*?speed=\S+|frame=\s*\d+.*?speed=\S+)")

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        _slot = f"ffmpeg_{id(proc)}"  # 心跳线程与完成行共用同一 slot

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
            """逐行读取 stdout；-progress pipe:1 时解析结构化进度。"""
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
                    # 00:01:23.456789 → 00:01:23.45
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
            logger.info(
                "执行完成，耗时 %.2f 秒  输出 %s  (%.2f MB)",
                elapsed,
                Path(out_path).name if out_path else "-",
                size_mb,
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
    ) -> dict:
        """视觉无损重压缩：CQ 18 (NVENC) / CRF 18 (x264)，音频流直通，不改变分辨率。

        Args:
            input_path:  源视频路径
            output_path: 压缩输出路径
        """
        inp = Path(input_path)
        if not inp.exists():
            raise FileNotFoundError(f"Input file not found: {inp}")

        # run() 只注入 -gpu flag，不做编码器切换，所以这里自己判断
        # CQ/CRF 26：肉眼高质量，比"视觉无损"(18)体积缩小约 50%，适合平台上传
        if FfmpegTool()._check_gpu_available():
            codec_args = ["-c:v", "h264_nvenc", "-preset", "p5", "-rc", "vbr", "-cq", "26"]
        else:
            codec_args = ["-c:v", "libx264", "-crf", "26", "-preset", "slow"]

        # 微调三通道增益以破坏像素级视觉指纹，肉眼不可见（±0.3% 级别）。
        _fingerprint_vf = "colorchannelmixer=rr=1.003:gg=0.997:bb=1.002"

        return FfmpegTool.run(
            ["-i", str(inp)]
            + codec_args
            + ["-vf", _fingerprint_vf, "-c:a", "copy", "-map_metadata", "0", str(output_path)]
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
