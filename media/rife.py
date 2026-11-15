"""RIFE 视频插帧引擎(HDv3,流式三线程管线 + 动态 worker)。
(自 src/engines/rife_engine.py 移植,业务逻辑零改动;适配:与其他重型引擎同规——
推理期间不产 INFO 行(基类 infer:start/finish 配对卡片承载计时),周期进度降
DEBUG(5s 节流)仅收尾一行 INFO 汇总;权重路径改 CWD 相对 checkpoints/rife/。)
"""
import logging
from ..base import BaseModel, fetch_model, load_local_first, models_dir
from .ffmpeg_tool import FfmpegTool, resolve_output_format
logger = logging.getLogger(__name__)
from typing import Any, Optional, Union
from pathlib import Path
import torch
import numpy as np
import cv2
import shutil
import sys
import subprocess
import contextlib
import threading
import time
from queue import Full, Queue
from concurrent.futures import ThreadPoolExecutor, Future
from dataclasses import dataclass


class RifeEngine(BaseModel):
    """RIFE 视频调速引擎。
    
    减速（target > current）：RIFE AI 帧插值，生成平滑中间帧
    加速（target < current）：均匀抽帧，保护首尾帧
    
    代码：src/engines/rife/IFNet_HDv3.py
    权重：checkpoints/rife/flownet.pkl
    
    接口地址：engines.RifeEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
      batch：可选非空 [{kwargs: {...}}, ...]，与顶层 args/kwargs 互斥。
        一次加载后按顺序处理多个切片，返回同序结果列表；每项前检查取消，结束后释放。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
      warmup_video：Optional[Union[str, Path]]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      input_path：Union[str, Path]；必填。
      output_path：Union[str, Path]；必填。
      target_duration：Optional[float]；可省略，默认 None。
      speed_ratio：Optional[float]；可省略，默认 None。
    
    参数与结果说明：
    调整视频片段速度以匹配目标时长。
    
    Args:
        input_path:      输入视频（纯视频轨）
        output_path:     输出视频
        target_duration: 目标时长（秒），与 speed_ratio 二选一
        speed_ratio:     速度比（>1 加速，<1 减速）
    
    Returns:
        {"output": str, "original_duration": float,
         "actual_duration": float, "method": str, "frames_changed": int}
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """

    ENV = 'hf4-media'
    HEAVY_INFERENCE = True   # 载权重上 GPU:任意域可调用(执行槽串行)
    MODEL_PARALLEL = True    # 不可并发:单实例接管所有显卡(自带 24-worker 多卡池),批量宽度固定 1
    # 这个数只是加载前的显存闸门(所有卡合计),不是预留。RIFE 只有 flownet(~20MB) + 帧缓冲,
    # 2 GB 足够;原来按"单卡 3G×2"估的 6.0 会把空闲 5.8 GB 的机器误判成不够(实测踩过)。
    VRAM_GB = 2.0
    SUBPROCESS_INFER = False # 留进程内:自带 24-worker 多卡子进程池,再套一层 spawn 会子进程嵌套 spawn
    SUBPROCESS_INFER_OPTOUT = "自带 24-worker 多卡子进程池,重工作已在其子进程内;再套 spawn 会嵌套"

    # _INFER_PROGRESS_REFRESH_SEC = 0.0  # 自带 stdout 帧进度；不写 stderr 单行计时
    _MODEL_NAME   = "rife-v4"
    _CODE_DIR     = Path(__file__).parent / "rife_hdv3"   # 模型代码包(sys.path 注入加载;避免与本模块同名)
    _CKPT_PATH    = models_dir() / "rife" / "flownet.pkl"   # import 时定值:组装点已先导出 env
    # 模型镜像(Gitea meta-models release model-artifacts)里的一份原样搬运:
    # 资产名 / sha256 / 字节数。上游 hzwer/ECCV2022-RIFE 只发 Google Drive,取不到。
    _CKPT_ASSET   = "rife-flownet-fe854fc89965.pkl"
    _CKPT_SHA256  = "fe854fc8996547c953f732aaa3b78cae76cc0a12833ae856ea0749c4c570d7d8"
    _CKPT_BYTES   = 12186817
    _SCALE_LIST   = [8.0, 4.0, 2.0]
    _ENCODER_FALLBACK = "libx264"
    # 实测甜点：单卡 6 路约 80fps（再高收益变小还可能争用），无需再拉高并发。
    _MAX_WORKERS_PER_GPU = 12
    _MAX_TOTAL_WORKERS = 24  # 双卡 ×12；单卡时槽位数自然为 12
    _MIN_FREE_VRAM_MB = 1000
    _SCALE_CHECK_INTERVAL = 12
    _USE_FP16 = True
    # 关闭运行时按显存缩并发，稳定保持每卡 12 槽；显存不足时仍靠 OOM 降级线性插帧。
    _ENABLE_DYNAMIC_WORKER_SCALE = False
    # frac 落在源帧边缘区间内时直接输出源帧，跳过 RIFE 推理；提高低倍率减速性能。
    _NEAR_EDGE_THRESHOLD = 0.25
    
    @staticmethod
    def _encoder_quality_args(encoder: str) -> list[str]:
        if "nvenc" in encoder:
            return ["-rc", "vbr", "-cq", "18"]
        return []

    # WSL2 下多线程同时触发 Triton JIT 会死锁；序列化每个 worker 的首次编译
    _GLOBAL_COMPILE_LOCK: threading.Lock = threading.Lock()

    @dataclass
    class _WorkerSlot:
        device: str
        model: object = None
        lock: object = None

    def __init__(self, device_id: Optional[int] = None, warmup_video: Optional[Union[str, Path]] = None):
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"
        self._warmup_video = Path(warmup_video) if warmup_video is not None else None

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        """加载 RIFE IFNet flownet（本地优先，缺则从模型镜像取，带 sha256 校验）。"""
        local_device = device_id if device_id is not None else self.device

        # IFNet_HDv3 依赖 model/ 子目录，需将 code_dir 和其 model/ 都加入 path
        for p in [str(self._CODE_DIR.absolute()), str((self._CODE_DIR / "model").absolute())]:
            if p not in sys.path:
                sys.path.insert(0, p)

        from IFNet_HDv3 import IFNet  # type: ignore[import]

        def _fetch() -> None:
            # 权重原本是人工拷进 checkpoints/rife/ 的，缺了就直接抛错跑不下去；
            # 这里接上模型镜像（GitLab 主 / Gitea 兜底），装完即用。
            self._CKPT_PATH.parent.mkdir(parents=True, exist_ok=True)
            fetch_model(self._CKPT_ASSET, self._CKPT_PATH, self._CKPT_SHA256,
                        size=self._CKPT_BYTES, desc="RIFE flownet")

        local_state = load_local_first(
            lambda: torch.load(str(self._CKPT_PATH), map_location=local_device, weights_only=True),
            fetch=_fetch, desc="RIFE flownet")

        local_flownet = IFNet()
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
        # 仅在调用方传入 warmup_video 时才执行 torch.compile 预热；
        # 未传入时保持 eager 模式，避免形状不匹配导致首段在后台线程触发
        # Triton 重编译（WSL2 下会死锁或大幅降速）。
        if self._warmup_video is not None and torch.cuda.is_available() and hasattr(torch, "compile"):
            self._precompile_workers()
        logger.info("RIFE worker slots: %s active=%s devices=%s", len(self._worker_slots), self._active_workers, [s.device for s in self._worker_slots[: self._active_workers]], extra={'layer': "ENGINES", 'component': "RifeEngine"})

    def _infer_impl(
        self,
        input_path: Union[str, Path],
        output_path: Union[str, Path],
        target_duration: Optional[float] = None,
        speed_ratio: Optional[float] = None,
        output_format: Optional[str] = None,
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

        if local_orig_dur <= 0:
            shutil.copy2(str(local_in), str(local_out))
            logger.warning("RifeEngine: 源文件时长为 0，跳过插帧直接复制 path=%s", local_in, extra={'layer': "ENGINES", 'component': "RifeEngine"})
            return {
                "output": str(local_out),
                "original_duration": 0.0,
                "actual_duration": 0.0,
                "method": "copy_zero_duration",
                "frames_changed": 0,
            }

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
                    output_format=output_format,
                )
                local_method = "rife_interpolate"
            else:
                # 加速：ffmpeg setpts 压时间戳 + fps 滤镜重采样到源帧率，完全不读帧到内存。
                # 关键：setpts 只改 PTS、不丢帧，纯 setpts 输出是变帧率(帧数不变、PTS 压缩)；
                # 后续 concat -c:v copy +genpts 会把这些多余帧按 CFR 重排，使该段实际播放变慢、
                # 视频逐段落后音频(长视频后半段累计差数秒)。叠加 fps={源帧率} 强制丢帧到 CFR 网格，
                # 帧数=target_count，与减速/原速段帧率一致，concat 才精确。
                local_pts = round(1.0 / local_ratio, 6)
                FfmpegTool.run([
                    "-i", str(local_in),
                    "-an",
                    "-vf", f"setpts={local_pts}*(PTS-STARTPTS),fps={local_fps_str}",
                    "-c:v", local_encoder, "-preset", "fast",
                    *self._encoder_quality_args(local_encoder),
                    "-f", resolve_output_format(local_out, output_format),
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
            local_vstream = FfmpegTool.probe_video_stream(input_path)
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
        if FfmpegTool.has_encoder("h264_nvenc"):
            return "h264_nvenc"
        return RifeEngine._ENCODER_FALLBACK

    def _insert_frames_streaming(
        self,
        input_path: Path,
        output_path: Path,
        fps_str: str,
        encoder: str,
        orig_count: int,
        target_count: int,
        output_format: Optional[str] = None,
    ) -> int:
        """逐帧流式插值：读帧/多模型并发推理/rawvideo 管道编码三阶段流水并发。

        死锁防护(生产实录 2026-07-20:写出线程无声死亡→有界队列满→生产者无超时
        put() 永久阻塞,任务挂死 6 小时,GPU 0%、零日志):
          · 线程死亡必须留遗言(logger.error,不再只 append 进内存列表);
          · 一切跨线程 put 走 _guarded_put:带超时循环,发现对端已死/停机即显式抛错;
          · 收尾 finally 先 stop 再限时 join,绝不在收尾处二次卡死。"""
        local_frame_queue: Queue[np.ndarray | None] = Queue(maxsize=32)
        local_write_queue: Queue[tuple[int, np.ndarray] | None] = Queue(maxsize=128)
        local_errors: list[Exception] = []
        local_stop = threading.Event()
        local_ffmpeg_proc = None
        local_profile_lock = threading.Lock()
        local_profile = {"read_s": 0.0, "infer_s": 0.0, "write_s": 0.0, "pairs": 0, "rife_skipped": 0}

        def _guarded_put(q: Queue, item: Any) -> None:
            """有界队列写入:对端死亡/停机时显式失败,绝不无限阻塞。"""
            while True:
                if local_errors:
                    raise RuntimeError(
                        f"RIFE 流水线对端线程已死亡,停止投递(死因:{local_errors[0]})")
                if local_stop.is_set():
                    raise RuntimeError("RIFE 流水线已停机,停止投递")
                try:
                    q.put(item, timeout=2.0)
                    return
                except Full:
                    continue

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
                    _guarded_put(local_frame_queue, frame)
            except Exception as exc:  # noqa: BLE001 — 临终遗言:死亡必须可见
                local_errors.append(exc)
                logger.error("RIFE 读帧线程死亡(流水线将显式失败,不再静默):%s", exc, extra={'layer': "ENGINES", 'component': "RifeEngine"})
            finally:
                local_cap.release()
                with contextlib.suppress(Exception):
                    local_frame_queue.put(None, timeout=2.0)   # 哨兵尽力投递,失败也不卡收尾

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
                    "-f", resolve_output_format(output_path, output_format),
                    str(output_path),
                ]
                local_ffmpeg_proc = FfmpegTool.popen(
                    local_cmd[1:],  # popen 自己前置 ["ffmpeg"]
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
            except Exception as exc:  # noqa: BLE001 — 临终遗言:死亡必须可见
                local_errors.append(exc)
                logger.error("RIFE 写出线程死亡(流水线将显式失败,不再静默):%s", exc, extra={'layer': "ENGINES", 'component': "RifeEngine"})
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
        _guarded_put(local_write_queue, (local_written_idx, local_prev))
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
        local_last_report_ts = 0.0   # SSE 进度扇出的时间节流锚(见 _report_progress 的 1s 门:
        #                              logger.progress 有订阅者时每帧都 fanout,80fps 不限流会刷爆慢订阅队列)
        local_start_time = time.perf_counter()

        def _report_progress(force: bool = False) -> None:
            nonlocal local_last_reported, local_last_report_ts
            if target_count <= 0:
                return
            if not force and (local_written_idx - local_last_reported) < 1:
                return
            _now = time.perf_counter()
            if not force and _now - local_last_report_ts < 1.0:
                return   # live 进度走 SSE(廉价、无持久),1s 节流够顺滑又不刷爆
            local_last_report_ts = _now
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
            _msg = (
                "%d/%d frames (%5.1f%%)"
                " | elapsed: %6.1fs | speed: %5.1f fps | eta: %6.1fs"
                " | prof r/i/w=%4.1f/%4.1f/%4.1f%%"
                " | pairs=%d skipped=%d" % (
                    local_written_idx, target_count, local_pct,
                    local_elapsed, local_fps, local_eta,
                    local_read_pct, local_infer_pct, local_write_pct,
                    local_pairs, local_rife_skipped)
            )
            # 与其他重型引擎同规:推理期间不产 INFO 行(卡片交给基类 infer:start/finish 配对)。
            # 周期进度走 **logger.progress**(SSE 实时扇出:不落 hub_logs、不进控制台;前端按
            # key 原地刷同一行 + frac 进度条),done=force 收尾清行;仅收尾再补一条 INFO 汇总入库。
            logger.info(_msg, extra={'ephemeral': True, 'layer': "ENGINES", 'component': "RifeEngine", 'key': "rife_interp", 'frac': local_pct / 100.0, 'done': force})
            if force:
                logger.info("%s", _msg, extra={'layer': "ENGINES", 'component': "RifeEngine"})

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
                    _guarded_put(local_write_queue, (local_written_idx, local_frame))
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
                    _wid = local_pair_idx % self._active_workers
                    local_pending[local_pair_idx] = local_executor.submit(
                        self._rife_pair_parallel_task,
                        _wid, local_prev, local_cur, local_fracs, local_include_cur,
                        local_profile, local_profile_lock,
                    )
                    local_pair_idx += 1
                    local_prev = local_cur
                    local_submitted += 1
                    _refresh_worker_scale()

                    if len(local_pending) >= local_max_pending:
                        _flush_ready(force_block=True)
                    else:
                        _flush_ready(force_block=False)

                # 处理剩余任务，严格按 pair 顺序回收。
                while local_pending:
                    _flush_ready(force_block=True)
        finally:
            local_stop.set()                       # 解锁一切守护式 put(读侧若在等会显式退出)
            with contextlib.suppress(Exception):
                local_write_queue.put(None, timeout=2.0)   # 哨兵尽力投递
            local_reader.join(timeout=10.0)
            local_writer.join(timeout=30.0)        # 限时:线程泄漏警告一声,绝不卡收尾
            for t, nm in ((local_reader, "读帧"), (local_writer, "写出")):
                if t.is_alive():
                    logger.warning("RIFE %s线程未在限时内退出(daemon,随进程回收)", nm, extra={'layer': "ENGINES", 'component': "RifeEngine"})
            _report_progress(force=True)

        if local_errors:
            raise RuntimeError(f"Streaming pipeline failed: {local_errors[0]}")

        return local_changed

    def _build_worker_slots(self) -> list["_WorkerSlot"]:
        """构建 worker 槽位（跨 GPU 交错分配，避免单卡先吃满）。"""
        local_slots: list[RifeEngine._WorkerSlot] = []
        if torch.cuda.is_available() and self.device != "cpu":
            local_gpu_count = torch.cuda.device_count()
            _slots_per_gpu = self._MAX_WORKERS_PER_GPU
            for slot_round in range(_slots_per_gpu):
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

    def _precompile_workers(self) -> None:
        """在主线程（无 subprocess）中顺序编译所有 worker 模型并预热。

        第一个 worker 触发真实 Triton JIT 编译（约 30-60s），后续 worker
        从磁盘缓存加载已编译 kernel（每个约 2-5s）。完成后 slot.model 已就绪，
        推理阶段 _get_worker_model 直接返回，不再触发任何编译。
        """
        # 用实际输入形状预热，确保 CUDA graph 也随 Triton kernel 一并捕获。
        # 从传入视频探测分辨率，按 RIFE 的 32 对齐规则推算 tensor 形状。
        _ph, _pw = 1088, 1920  # 默认 1080p padded
        if self._warmup_video is not None and self._warmup_video.exists():
            _w, _h = FfmpegTool.get_video_dimensions(self._warmup_video)
            if _w > 0 and _h > 0:
                _ph = (((_h - 1) // 32) + 1) * 32
                _pw = (((_w - 1) // 32) + 1) * 32
        _warmup_shape = (1, 6, _ph, _pw)
        import torch._dynamo as _dynamo
        _seen: set[str] = set()
        for slot in self._worker_slots:
            # 编译前检查：若已累积的帧编译数接近 cache_size_limit，先清空再编译，
            # 避免不同 Engine 实例或多分辨率积累打满缓存触发告警；未满则保留已有编译图。
            _limit = _dynamo.config.cache_size_limit
            _current = _dynamo.utils.counters["frames"].get("ok", 0)
            if _current >= max(1, _limit - 2):
                logger.debug("Dynamo cache 接近上限 (%d/%d)，清理后重编译", _current, _limit, extra={'layer': "ENGINES", 'component': "RifeEngine"})
                _dynamo.reset()
            m = self._model_cls()
            m.load_state_dict(self._model_state_cpu)
            m.to(slot.device).half().eval()
            # dynamic=True: 符号形状追踪，不同分辨率共用同一编译版本，减少 cache 占用
            m = torch.compile(m, mode="default", dynamic=True)
            _dummy = torch.zeros(*_warmup_shape, device=slot.device, dtype=torch.float16)
            with torch.inference_mode():
                m(_dummy, self._SCALE_LIST)
            del _dummy
            slot.model = m

    def _get_worker_model(self, worker_id: int):
        """按 worker 槽位懒加载独立模型（编译时已在 _precompile_workers 完成）。"""
        local_slot = self._worker_slots[worker_id]
        if local_slot.model is None:
            assert local_slot.lock is not None
            with local_slot.lock:  # pyright: ignore[reportGeneralTypeIssues]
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

    def _release_resources(self) -> None:
        # 额外:清多卡 worker 槽的模型引用(基类兜底 self.model 与显存回收)
        if hasattr(self, "_worker_slots"):
            for local_slot in self._worker_slots:
                local_slot.model = None
