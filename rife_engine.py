from .base import BaseModel
from .ffmpeg_tool import FfmpegTool
from src.common import logger
from src.common.logger import finalize_console_refresh_line
from typing import Optional, Union
from pathlib import Path
import torch
import numpy as np
import cv2
import shutil
import sys
import subprocess
import json
import threading
import time
from queue import Queue
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass


class RifeEngine(BaseModel):
    """RIFE 视频调速引擎。

    减速（target > current）：RIFE AI 帧插值，生成平滑中间帧
    加速（target < current）：均匀抽帧，保护首尾帧

    代码：src/engines/rife/IFNet_HDv3.py
    权重：checkpoints/rife/flownet.pkl
    """

    _INFER_PROGRESS_REFRESH_SEC = 0.0  # 自带 stdout 帧进度；不写 stderr 单行计时
    _MODEL_NAME   = "rife-v4"
    _CODE_DIR     = Path(__file__).parent / "rife"
    _CKPT_PATH    = Path(__file__).parent.parent.parent / "checkpoints" / "rife" / "flownet.pkl"
    _SCALE_LIST   = [4.0, 2.0, 1.0]
    _ENCODER_FALLBACK = "libx264"
    # 实测甜点：单卡 6 路约 80fps（再高收益变小还可能争用），无需再拉高并发。
    _MAX_WORKERS_PER_GPU = 6
    _MAX_TOTAL_WORKERS = 12  # 双卡 ×6；单卡时槽位数自然为 6
    _MIN_FREE_VRAM_MB = 1000
    _SCALE_CHECK_INTERVAL = 12
    _USE_FP16 = True
    # 关闭运行时按显存缩并发，稳定保持每卡 6 槽；显存不足时仍靠 OOM 降级线性插帧。
    _ENABLE_DYNAMIC_WORKER_SCALE = False
    # frac 落在源帧 25% 区间内时直接输出源帧，跳过 RIFE 推理；提高低倍率减速性能。
    _NEAR_EDGE_THRESHOLD = 0.25

    @staticmethod
    def _encoder_quality_args(encoder: str) -> list[str]:
        if "nvenc" in encoder:
            return ["-rc", "vbr", "-cq", "18"]
        return []

    @dataclass
    class _WorkerSlot:
        device: str
        model: object = None
        lock: object = None

    def __init__(self, device_id: Optional[int] = None):
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 RIFE IFNet flownet。"""
        local_device = device_id if device_id is not None else self.device

        if not self._CKPT_PATH.exists():
            raise FileNotFoundError(f"RIFE 权重不存在: {self._CKPT_PATH}")

        # IFNet_HDv3 依赖 model/ 子目录，需将 code_dir 和其 model/ 都加入 path
        for p in [str(self._CODE_DIR.absolute()), str((self._CODE_DIR / "model").absolute())]:
            if p not in sys.path:
                sys.path.insert(0, p)

        from IFNet_HDv3 import IFNet  # type: ignore[import]

        local_flownet = IFNet()
        local_state   = torch.load(str(self._CKPT_PATH), map_location=local_device, weights_only=True)
        local_state   = {k.replace("module.", ""): v for k, v in local_state.items()}
        local_flownet.load_state_dict(local_state)
        local_flownet.to(local_device)
        if self._USE_FP16 and str(local_device).startswith("cuda"):
            local_flownet.half()
        local_flownet.eval()

        self.model         = local_flownet
        self._torch_device = local_device
        self._model_cls = IFNet
        self._model_source = str(self._CKPT_PATH.resolve())
        self._model_cache_path = str(self._CKPT_PATH.parent.resolve())
        # 保留 CPU 权重供并发工作线程创建独立模型实例。
        self._model_state_cpu = {k: v.detach().cpu() for k, v in local_state.items()}
        self._worker_slots = self._build_worker_slots()
        self._active_workers = max(1, min(len(self._worker_slots), self._recommend_worker_count()))
        logger.info(
            "RIFE worker slots: %s active=%s devices=%s",
            len(self._worker_slots), self._active_workers,
            [s.device for s in self._worker_slots[: self._active_workers]],
            layer="ENGINE", component="RifeEngine",
        )

    def _infer_impl(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        target_duration: Optional[float] = None,
        speed_ratio: Optional[float] = None,
    ) -> dict:
        """调整视频片段速度以匹配目标时长。

        Args:
            input_path:      输入视频（纯视频轨）
            output_path:     输出视频
            target_duration: 目标时长（秒），与 speed_ratio 二选一
            speed_ratio:     速度比（>1 加速，<1 减速）

        Returns:
            {"output": str, "original_duration": float,
             "actual_duration": float, "method": str, "frames_changed": int}
        """
        local_in  = Path(input_path)
        local_out = Path(output_path)
        local_out.parent.mkdir(parents=True, exist_ok=True)

        if not local_in.exists():
            raise FileNotFoundError(f"Input video not found: {local_in}")

        local_orig_dur = FfmpegTool.get_duration(str(local_in), strict=True)

        if target_duration is not None and target_duration > 0:
            local_ratio = local_orig_dur / target_duration
        elif speed_ratio is not None:
            local_ratio = float(speed_ratio)
        else:
            raise ValueError("Provide either target_duration or speed_ratio")

        if abs(local_ratio - 1.0) < 0.02:
            shutil.copy2(str(local_in), str(local_out))
            return {
                "output": str(local_out),
                "original_duration": local_orig_dur,
                "actual_duration": local_orig_dur,
                "method": "copy",
                "frames_changed": 0,
            }

        local_fps, local_orig_count, local_fps_str = self._probe_video_info(local_in, local_orig_dur)
        local_target_count = max(2, round(local_orig_count / local_ratio))
        local_frames_diff  = local_target_count - local_orig_count

        local_encoder = self._select_video_encoder()

        try:
            if local_frames_diff > 0:
                # 减速：读帧/并发推理后直接通过 rawvideo 管道编码，避免逐帧落盘。
                local_changed = self._insert_frames_streaming(
                    local_in,
                    local_out,
                    local_fps_str,
                    local_encoder,
                    local_orig_count,
                    local_target_count,
                )
                local_method = "rife_interpolate"
            else:
                # 加速：纯 ffmpeg setpts，完全不读帧到内存
                local_pts = round(1.0 / local_ratio, 6)
                FfmpegTool.run([
                    "-i", str(local_in),
                    "-an",
                    "-vf", f"setpts={local_pts}*PTS",
                    "-c:v", local_encoder, "-preset", "fast",
                    *self._encoder_quality_args(local_encoder),
                    str(local_out),
                ])
                return {
                    "output":            str(local_out),
                    "original_duration": round(local_orig_dur, 3),
                    "actual_duration":   round(local_target_count / local_fps, 3),
                    "method":            "smart_decimate",
                    "frames_changed":    local_orig_count - local_target_count,
                }

        finally:
            pass

        return {
            "output":            str(local_out),
            "original_duration": round(local_orig_dur, 3),
            "actual_duration":   round(local_target_count / local_fps, 3),
            "method":            local_method,
            "frames_changed":    local_changed,
        }

    @staticmethod
    def _safe_parse_fps(value: str | None) -> float:
        """解析 ffprobe 的 r_frame_rate（如 30000/1001）。"""
        if not value:
            return 30.0
        if "/" in value:
            num_str, den_str = value.split("/", 1)
            try:
                num = float(num_str)
                den = float(den_str)
                if den > 0:
                    return num / den
            except Exception:
                return 30.0
        try:
            fps = float(value)
            return fps if fps > 0 else 30.0
        except Exception:
            return 30.0

    def _probe_video_info(self, input_path: Path, orig_duration: float) -> tuple[float, int, str]:
        """读取视频 fps 与帧数，失败时提供稳定兜底。返回 (fps_float, frame_count, fps_str)。"""
        local_fps = 30.0
        local_fps_str = "30"
        local_count = 0
        try:
            local_probe = subprocess.run(
                ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_streams", str(input_path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=15,
            )
            if local_probe.returncode == 0 and local_probe.stdout:
                local_data = json.loads(local_probe.stdout)
                local_vstream = next(
                    (s for s in local_data.get("streams", []) if s.get("codec_type") == "video"),
                    {},
                )
                local_fps_str = local_vstream.get("r_frame_rate") or "30"
                local_fps = self._safe_parse_fps(local_fps_str)
                local_count = int(local_vstream.get("nb_frames", 0) or 0)
        except Exception:
            pass

        if local_count <= 0:
            local_cap = cv2.VideoCapture(str(input_path))
            local_cap_count = int(local_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            local_cap_fps = float(local_cap.get(cv2.CAP_PROP_FPS) or 0.0)
            local_cap.release()
            if local_cap_fps > 1e-6:
                local_fps = local_cap_fps
                local_fps_str = str(local_cap_fps)
            if local_cap_count > 0:
                local_count = local_cap_count

        if local_count <= 0:
            local_count = max(2, round(orig_duration * local_fps))
        if local_fps <= 1e-6:
            local_fps = 30.0
            local_fps_str = "30"
        return local_fps, local_count, local_fps_str

    @staticmethod
    def _select_video_encoder() -> str:
        """优先 NVENC，不可用时回退 libx264。"""
        try:
            local_encoders = subprocess.run(
                ["ffmpeg", "-hide_banner", "-encoders"],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=10,
            )
            if local_encoders.returncode == 0 and "h264_nvenc" in local_encoders.stdout:
                return "h264_nvenc"
        except Exception:
            pass
        return RifeEngine._ENCODER_FALLBACK

    def _insert_frames_streaming(
        self,
        input_path: Path,
        output_path: Path,
        fps_str: str,
        encoder: str,
        orig_count: int,
        target_count: int,
    ) -> int:
        """逐帧流式插值：读帧/多模型并发推理/rawvideo 管道编码三阶段流水并发。"""
        local_frame_queue: Queue[np.ndarray | None] = Queue(maxsize=32)
        local_write_queue: Queue[tuple[int, np.ndarray] | None] = Queue(maxsize=128)
        local_errors: list[Exception] = []
        local_ffmpeg_proc = None
        local_profile_lock = threading.Lock()
        local_profile = {"read_s": 0.0, "infer_s": 0.0, "write_s": 0.0, "pairs": 0, "rife_skipped": 0}

        def _reader() -> None:
            local_cap = cv2.VideoCapture(str(input_path))
            try:
                while True:
                    local_t0 = time.perf_counter()
                    ok, frame = local_cap.read()
                    local_t1 = time.perf_counter()
                    with local_profile_lock:
                        local_profile["read_s"] += (local_t1 - local_t0)
                    if not ok or frame is None:
                        break
                    local_frame_queue.put(frame)
            except Exception as exc:  # pragma: no cover - safety net
                local_errors.append(exc)
            finally:
                local_cap.release()
                local_frame_queue.put(None)

        def _writer(local_width: int, local_height: int) -> None:
            nonlocal local_ffmpeg_proc
            try:
                # raw BGR24 → yuv420p + 明确 bt709，避免 NVENC/Windows 播放器色度解析异常（绿屏/打不开）。
                local_cmd = [
                    "ffmpeg",
                    "-y",
                    "-f", "rawvideo",
                    "-pix_fmt", "bgr24",
                    "-s", f"{local_width}x{local_height}",
                    "-r", fps_str,
                    "-i", "-",
                    "-an",
                    "-vf", "format=yuv420p",
                    "-colorspace", "bt709",
                    "-color_primaries", "bt709",
                    "-color_trc", "bt709",
                    "-c:v", encoder,
                    "-preset", "fast",
                    *self._encoder_quality_args(encoder),
                    "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart",
                    str(output_path),
                ]
                local_ffmpeg_proc = subprocess.Popen(
                    local_cmd,
                    stdin=subprocess.PIPE,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                )
                if local_ffmpeg_proc.stdin is None:
                    raise RuntimeError("Failed to open ffmpeg stdin for rawvideo pipe")

                local_expected_idx = 1
                while True:
                    item = local_write_queue.get()
                    if item is None:
                        break
                    idx, frame = item
                    if idx != local_expected_idx:
                        raise RuntimeError(
                            f"Frame order mismatch: expected {local_expected_idx}, got {idx}"
                        )
                    local_expected_idx += 1
                    local_t0 = time.perf_counter()
                    local_bytes = np.ascontiguousarray(frame, dtype=np.uint8).tobytes()
                    local_ffmpeg_proc.stdin.write(local_bytes)
                    local_t1 = time.perf_counter()
                    with local_profile_lock:
                        local_profile["write_s"] += (local_t1 - local_t0)
                local_ffmpeg_proc.stdin.close()
                local_stderr = ""
                if local_ffmpeg_proc.stderr is not None:
                    local_stderr = local_ffmpeg_proc.stderr.read().decode("utf-8", errors="replace")
                local_ret = local_ffmpeg_proc.wait()
                if local_ret != 0:
                    raise RuntimeError(f"ffmpeg pipe encode failed (code={local_ret}): {local_stderr}")
            except Exception as exc:  # pragma: no cover - safety net
                local_errors.append(exc)
                if local_ffmpeg_proc is not None:
                    try:
                        local_ffmpeg_proc.kill()
                    except Exception:
                        pass

        local_reader = threading.Thread(target=_reader, daemon=True)
        local_reader.start()

        local_prev = local_frame_queue.get()
        if local_prev is None:
            local_reader.join(timeout=1)
            raise RuntimeError(f"Failed to read video frames: {input_path}")
        local_h, local_w = local_prev.shape[:2]
        local_writer = threading.Thread(target=_writer, args=(local_w, local_h), daemon=True)
        local_writer.start()

        local_written_idx = 1
        local_write_queue.put((local_written_idx, local_prev))
        local_changed = target_count - orig_count  # 新增帧数（返回值）

        # 预计算每对相邻 source 帧对应的 output 帧时间位置（均匀时间线）。
        # s_k = k * (N-1) / (M-1) 使首末 output 帧精确对齐首末 source 帧，
        # 中间帧均匀分布，彻底消除 Bresenham 累加器导致的忽快忽慢卡顿。
        local_pair_data: list[tuple[list[float], bool]] = [
            ([], False) for _ in range(orig_count - 1)
        ]
        for _k in range(1, target_count):
            _s = _k * (orig_count - 1) / (target_count - 1)
            _i = min(int(_s), orig_count - 2)
            _frac = _s - _i
            _fracs, _inc = local_pair_data[_i]
            if _frac >= 1.0 - 1e-9:   # ≈ source[_i+1]，直接输出源帧
                local_pair_data[_i] = (_fracs, True)
            else:
                _fracs.append(_frac)
                local_pair_data[_i] = (_fracs, _inc)

        local_max_pending = max(2, self._active_workers)
        local_pair_idx = 0
        local_next_flush = 0
        local_pending: dict[int, Future[list[np.ndarray]]] = {}
        local_submitted = 0
        local_last_reported = 0
        local_start_time = time.perf_counter()
        _rife_slot = f"rife_{id(self)}_{local_start_time}"

        def _report_progress(force: bool = False) -> None:
            nonlocal local_last_reported
            if target_count <= 0:
                return
            if not force and (local_written_idx - local_last_reported) < 8:
                return
            local_last_reported = local_written_idx
            local_pct = min(100.0, (local_written_idx / target_count) * 100.0)
            local_elapsed = max(0.0, time.perf_counter() - local_start_time)
            local_fps = (local_written_idx / local_elapsed) if local_elapsed > 1e-6 else 0.0
            local_remaining_frames = max(0, target_count - local_written_idx)
            local_eta = (local_remaining_frames / local_fps) if local_fps > 1e-6 else 0.0
            with local_profile_lock:
                local_read_s = local_profile["read_s"]
                local_infer_s = local_profile["infer_s"]
                local_write_s = local_profile["write_s"]
                local_pairs = int(local_profile["pairs"])
                local_rife_skipped = int(local_profile["rife_skipped"])
            local_prof_total = local_read_s + local_infer_s + local_write_s
            if local_prof_total > 1e-6:
                local_read_pct = (local_read_s / local_prof_total) * 100.0
                local_infer_pct = (local_infer_s / local_prof_total) * 100.0
                local_write_pct = (local_write_s / local_prof_total) * 100.0
            else:
                local_read_pct = local_infer_pct = local_write_pct = 0.0
            logger.info(
                "%d/%d frames (%5.1f%%)"
                " | elapsed: %6.1fs | speed: %5.1f fps | eta: %6.1fs"
                " | prof r/i/w=%4.1f/%4.1f/%4.1f%%"
                " | pairs=%d skipped=%d",
                local_written_idx, target_count, local_pct,
                local_elapsed, local_fps, local_eta,
                local_read_pct, local_infer_pct, local_write_pct,
                local_pairs, local_rife_skipped,
                layer="MODEL", component="RifeEngine",
                console_line_refresh=True,
                console_refresh_slot=_rife_slot,
            )

        def _refresh_worker_scale() -> None:
            nonlocal local_max_pending
            if not self._ENABLE_DYNAMIC_WORKER_SCALE:
                return
            if local_submitted % self._SCALE_CHECK_INTERVAL != 0:
                return
            self._active_workers = max(1, min(len(self._worker_slots), self._recommend_worker_count()))
            local_max_pending = max(2, self._active_workers)

        def _flush_ready(force_block: bool = False) -> None:
            nonlocal local_written_idx, local_next_flush
            while local_next_flush in local_pending:
                local_future = local_pending[local_next_flush]
                if not force_block and not local_future.done():
                    break
                for local_frame in local_future.result():
                    local_written_idx += 1
                    local_write_queue.put((local_written_idx, local_frame))
                _report_progress(force=False)
                del local_pending[local_next_flush]
                local_next_flush += 1

        try:
            with ThreadPoolExecutor(max_workers=len(self._worker_slots)) as local_executor:
                for i in range(max(0, orig_count - 1)):
                    local_cur = local_frame_queue.get()
                    if local_cur is None:
                        break

                    local_fracs, local_include_cur = local_pair_data[i]
                    local_future: Future[list[np.ndarray]]
                    if local_fracs:
                        local_worker_id = local_pair_idx % self._active_workers
                        local_future = local_executor.submit(
                            self._rife_pair_parallel_task,
                            local_worker_id,
                            local_prev,
                            local_cur,
                            local_fracs,
                            local_include_cur,
                            local_profile,
                            local_profile_lock,
                        )
                    else:
                        _f1, _inc = local_cur, local_include_cur
                        local_future = local_executor.submit(
                            lambda _f=_f1, _ic=_inc: [_f] if _ic else []
                        )

                    local_pending[local_pair_idx] = local_future
                    local_pair_idx += 1
                    local_submitted += 1
                    local_prev = local_cur
                    _refresh_worker_scale()

                    if len(local_pending) >= local_max_pending:
                        _flush_ready(force_block=True)
                    else:
                        _flush_ready(force_block=False)

                # 处理剩余任务，严格按 pair 顺序回收。
                while local_pending:
                    _flush_ready(force_block=True)
        finally:
            local_write_queue.put(None)
            local_reader.join()
            local_writer.join()
            _report_progress(force=True)
            finalize_console_refresh_line(slot=_rife_slot)

        if local_errors:
            raise RuntimeError(f"Streaming pipeline failed: {local_errors[0]}")

        return local_changed

    def _build_worker_slots(self) -> list["_WorkerSlot"]:
        """构建 worker 槽位（跨 GPU 交错分配，避免单卡先吃满）。"""
        local_slots: list[RifeEngine._WorkerSlot] = []
        if torch.cuda.is_available() and self.device != "cpu":
            local_gpu_count = torch.cuda.device_count()
            # 交错构建：第 1 轮每卡 1 个，第 2 轮每卡再 1 个...
            # 这样 active_workers 增长时会自然分摊到多卡。
            for slot_round in range(self._MAX_WORKERS_PER_GPU):
                for gpu_idx in range(local_gpu_count):
                    local_slots.append(
                        self._WorkerSlot(device=f"cuda:{gpu_idx}", model=None, lock=threading.Lock())
                    )

        if not local_slots:
            local_slots.append(self._WorkerSlot(device=self._torch_device, model=None, lock=threading.Lock()))

        return local_slots[: self._MAX_TOTAL_WORKERS]

    def _recommend_worker_count(self) -> int:
        """根据当前显存余量推荐并发数；可关动态伸缩时固定用满槽位。"""
        if not torch.cuda.is_available() or self.device == "cpu":
            return 1
        if not self._ENABLE_DYNAMIC_WORKER_SCALE:
            return min(len(self._worker_slots), self._MAX_TOTAL_WORKERS)
        local_count = 0
        for gpu_idx in range(torch.cuda.device_count()):
            try:
                free_bytes, _ = torch.cuda.mem_get_info(gpu_idx)
                free_mb = int(free_bytes / (1024 * 1024))
            except Exception:
                free_mb = 0
            if free_mb >= self._MIN_FREE_VRAM_MB:
                local_count += max(1, min(self._MAX_WORKERS_PER_GPU, free_mb // self._MIN_FREE_VRAM_MB))
        if local_count <= 0:
            return 1
        return min(local_count, len(self._worker_slots), self._MAX_TOTAL_WORKERS)

    def _get_worker_model(self, worker_id: int):
        """按 worker 槽位懒加载独立模型。"""
        local_slot = self._worker_slots[worker_id]
        if local_slot.model is None:
            assert local_slot.lock is not None
            with local_slot.lock: #   # pyright: ignore[reportGeneralTypeIssues]
                if local_slot.model is None:
                    local_model = self._model_cls()
                    local_model.load_state_dict(self._model_state_cpu)
                    local_model.to(local_slot.device)
                    if self._USE_FP16 and str(local_slot.device).startswith("cuda"):
                        local_model.half()
                    local_model.eval()
                    local_slot.model = local_model
        return local_slot.model, local_slot

    def _rife_pair_parallel_task(
        self,
        worker_id: int,
        f0: np.ndarray,
        f1: np.ndarray,
        fracs: list[float],
        include_f1: bool,
        profile: dict | None = None,
        profile_lock: object = None,
    ) -> list[np.ndarray]:
        """并发线程任务：生成 (f0, f1) 间指定时间位置的帧，每对只推理一次 t=0.5。"""
        local_model, local_slot = self._get_worker_model(worker_id)
        assert local_slot.lock is not None
        local_t0 = time.perf_counter()
        try:
            with local_slot.lock:  # pyright: ignore[reportGeneralTypeIssues]
                infer_fn = lambda a, b: self._rife_infer_with_model(
                    local_model, a, b, local_slot.device
                )
                return self._rife_pair_at_fracs(f0, f1, fracs, include_f1, infer_fn)
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                if local_slot.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                return self._rife_pair_at_fracs_linear(f0, f1, fracs, include_f1)
            raise
        finally:
            if profile is not None and profile_lock is not None:
                local_t1 = time.perf_counter()
                _near = RifeEngine._NEAR_EDGE_THRESHOLD
                _skipped = fracs and not any(_near <= f <= 1.0 - _near for f in fracs)
                with profile_lock:  # pyright: ignore[reportGeneralTypeIssues]
                    profile["infer_s"] += (local_t1 - local_t0)
                    profile["pairs"] += 1
                    if _skipped:
                        profile["rife_skipped"] += 1

    def _rife_between_parallel_task(
        self,
        worker_id: int,
        f0: np.ndarray,
        f1: np.ndarray,
        n: int,
        profile: dict | None = None,
        profile_lock: object = None,
    ) -> list[np.ndarray]:
        """并发线程任务：使用槽位私有模型执行多帧插值。"""
        local_model, local_slot = self._get_worker_model(worker_id)
        assert local_slot.lock is not None
        local_t0 = time.perf_counter()
        try:
            with local_slot.lock:  # pyright: ignore[reportGeneralTypeIssues]
                return self._rife_between_with_infer(
                    f0,
                    f1,
                    n,
                    lambda a, b: self._rife_infer_with_model(local_model, a, b, local_slot.device),
                )
        except RuntimeError as exc:
            # 稳定性优先：OOM 时降级为线性插值，保证任务完成。
            if "out of memory" in str(exc).lower():
                if local_slot.device.startswith("cuda"):
                    torch.cuda.empty_cache()
                return [
                    cv2.addWeighted(f0, 1 - (j + 1) / (n + 1), f1, (j + 1) / (n + 1), 0)
                    for j in range(n)
                ]
            raise
        finally:
            if profile is not None and profile_lock is not None:
                local_t1 = time.perf_counter()
                with profile_lock:  # pyright: ignore[reportGeneralTypeIssues]
                    profile["infer_s"] += (local_t1 - local_t0)
                    profile["pairs"] += 1

    # ─── 插帧辅助 ─────────────────────────────────────────────────────────────

    @staticmethod
    def _rife_pair_at_fracs(
        f0: np.ndarray,
        f1: np.ndarray,
        fracs: list[float],
        include_f1: bool,
        infer_fn,
    ) -> list[np.ndarray]:
        """在 f0→f1 的指定时间位置生成帧。

        推理一次 t=0.5 中间帧，再线性混合至各目标时刻：
          frac ≤ 0.5: lerp(f0, mid, 2*frac)
          frac > 0.5: lerp(mid, f1, 2*(frac-0.5))

        fracs: 升序 ∈ (0,1) 的时间位置列表。
        include_f1: 是否在末尾追加 f1。
        """
        result: list[np.ndarray] = []
        if fracs:
            _near = RifeEngine._NEAR_EDGE_THRESHOLD
            needs_rife = any(_near <= f <= 1.0 - _near for f in fracs)
            mid: np.ndarray | None = infer_fn(f0, f1) if needs_rife else None
            for frac in fracs:
                if frac < _near:
                    result.append(f0)
                elif frac > 1.0 - _near:
                    result.append(f1)
                else:
                    assert mid is not None
                    if abs(frac - 0.5) < 1e-9:
                        result.append(mid)
                    elif frac < 0.5:
                        alpha = 2.0 * frac
                        result.append(cv2.addWeighted(f0, 1.0 - alpha, mid, alpha, 0))
                    else:
                        alpha = 2.0 * (frac - 0.5)
                        result.append(cv2.addWeighted(mid, 1.0 - alpha, f1, alpha, 0))
        if include_f1:
            result.append(f1)
        return result

    @staticmethod
    def _rife_pair_at_fracs_linear(
        f0: np.ndarray,
        f1: np.ndarray,
        fracs: list[float],
        include_f1: bool,
    ) -> list[np.ndarray]:
        """OOM 降级：纯线性像素混合，无需 GPU 推理。"""
        result = [cv2.addWeighted(f0, 1.0 - frac, f1, frac, 0) for frac in fracs]
        if include_f1:
            result.append(f1)
        return result

    # ─── 插帧（减速）─────────────────────────────────────────────────────────

    def _insert_frames(
        self,
        frames: list[np.ndarray],
        orig_count: int,
        target_count: int,
    ) -> tuple[list[np.ndarray], int]:
        """均匀时间线插帧（非流式路径）。"""
        local_result: list[np.ndarray] = [frames[0]]

        for i in range(orig_count - 1):
            fracs: list[float] = []
            include_f1 = False
            for _k in range(1, target_count):
                _s = _k * (orig_count - 1) / (target_count - 1)
                if int(min(_s, orig_count - 2)) != i:
                    continue
                _frac = _s - i
                if _frac >= 1.0 - 1e-9:
                    include_f1 = True
                else:
                    fracs.append(_frac)
            local_result.extend(
                self._rife_pair_at_fracs(frames[i], frames[i + 1], fracs, include_f1, self._rife_infer)
            )

        return local_result, target_count - orig_count

    def _rife_between(
        self,
        f0: np.ndarray,
        f1: np.ndarray,
        n: int,
    ) -> list[np.ndarray]:
        """在 f0 与 f1 之间插入 n 帧，失败时回退到线性混合。"""
        return self._rife_between_with_infer(f0, f1, n, self._rife_infer)

    def _rife_between_with_infer(
        self,
        f0: np.ndarray,
        f1: np.ndarray,
        n: int,
        infer_fn,
    ) -> list[np.ndarray]:
        """可注入推理函数的插帧逻辑（主线程/并发线程共用）。"""
        try:
            return self._rife_between_recursive_with_infer(f0, f1, n, infer_fn)
        except Exception:
            return [
                cv2.addWeighted(f0, 1 - (j + 1) / (n + 1), f1, (j + 1) / (n + 1), 0)
                for j in range(n)
            ]

    def _rife_between_recursive(
        self,
        f0: np.ndarray,
        f1: np.ndarray,
        n: int,
    ) -> list[np.ndarray]:
        """递归生成多帧中间结果，避免重复同一中间帧。"""
        return self._rife_between_recursive_with_infer(f0, f1, n, self._rife_infer)

    def _rife_between_recursive_with_infer(
        self,
        f0: np.ndarray,
        f1: np.ndarray,
        n: int,
        infer_fn,
    ) -> list[np.ndarray]:
        """递归生成多帧中间结果，推理函数可替换。"""
        if n <= 0:
            return []
        local_mid = infer_fn(f0, f1)
        if n == 1:
            return [local_mid]
        local_left_n = (n - 1) // 2
        local_right_n = n - 1 - local_left_n
        local_left = self._rife_between_recursive_with_infer(f0, local_mid, local_left_n, infer_fn)
        local_right = self._rife_between_recursive_with_infer(local_mid, f1, local_right_n, infer_fn)
        return local_left + [local_mid] + local_right

    def _rife_infer(self, f0: np.ndarray, f1: np.ndarray) -> np.ndarray:
        """单步 RIFE 插值：在 f0 和 f1 之间生成一帧。"""
        return self._rife_infer_with_model(self.model, f0, f1, self._torch_device)

    def _rife_infer_with_model(self, model, f0: np.ndarray, f1: np.ndarray, device: str) -> np.ndarray:
        """单步 RIFE 插值（指定模型实例）。"""
        local_h, local_w = f0.shape[:2]
        local_ph = ((local_h - 1) // 32 + 1) * 32
        local_pw = ((local_w - 1) // 32 + 1) * 32
        local_is_cuda = str(device).startswith("cuda")
        local_use_fp16 = self._USE_FP16 and local_is_cuda

        def to_tensor(img: np.ndarray) -> torch.Tensor:
            local_t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            local_t = local_t.permute(2, 0, 1).float() / 255.0
            local_t = local_t.unsqueeze(0)
            if local_use_fp16:
                local_t = local_t.half()
            return torch.nn.functional.pad(local_t, [0, local_pw - local_w, 0, local_ph - local_h])

        local_i0   = to_tensor(f0).to(device, non_blocking=True)
        local_i1   = to_tensor(f1).to(device, non_blocking=True)
        local_imgs = torch.cat((local_i0, local_i1), 1)

        with torch.inference_mode():
            # 模型已 .half() 时不要再套 autocast，避免半精度叠层导致输出色度异常。
            if local_use_fp16 and next(model.parameters()).dtype == torch.float16:
                _, _, local_merged = model(local_imgs, self._SCALE_LIST)
            elif local_use_fp16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    _, _, local_merged = model(local_imgs, self._SCALE_LIST)
            else:
                _, _, local_merged = model(local_imgs, self._SCALE_LIST)

        local_raw = local_merged[2][0, :, :local_h, :local_w].float()
        local_out = (local_raw.permute(1, 2, 0).detach().cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)
        return cv2.cvtColor(local_out, cv2.COLOR_RGB2BGR)

    # ─── 抽帧（加速）─────────────────────────────────────────────────────────

    @staticmethod
    def _remove_frames(
        frames: list[np.ndarray],
        orig_count: int,
        target_count: int,
    ) -> tuple[list[np.ndarray], int]:
        """均匀删帧，保护首尾帧。"""
        local_to_remove  = orig_count - target_count
        local_removable  = list(range(1, orig_count - 1))
        local_to_remove  = min(local_to_remove, len(local_removable))

        local_step       = len(local_removable) / local_to_remove if local_to_remove else 1
        local_delete_set = {
            local_removable[int(j * local_step)]
            for j in range(local_to_remove)
        }

        local_result = [f for i, f in enumerate(frames) if i not in local_delete_set]
        return local_result, len(local_delete_set)

    def _release_resources(self) -> None:
        if self.model is not None:
            del self.model
        if hasattr(self, "_worker_slots"):
            for local_slot in self._worker_slots:
                if local_slot.model is not None:
                    del local_slot.model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
