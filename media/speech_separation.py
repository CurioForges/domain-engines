"""语音分离引擎（Speech Separation）。
(自 src/engines/ss_engine.py 移植,业务逻辑零改动,仅换 logger/base import。)

使用 ClearerVoice-Studio 的 MossFormer2_SS_16K 模型将混合人声盲分离为 2 条独立音轨。
模型训练于 WSJ0-2mix，固定输出 2 轨，不依赖任何说话人参考音频。

分离结果不携带说话人身份信息，调用方需通过 Pyannote diarization 段落做能量匹配
来确定哪条轨道对应哪个说话人（见 S02 的 _assign_speakers）。

首次运行时模型权重自动从 HuggingFace 下载（约 400MB）。

**解码(替换官方 ``SpeechModel.decode``,实例级,读写/归一化仍走官方)**:官方对 >2s 输入按 2s 块、1.5s 步长分块,
块间按通道序号直接拼——PIT 模型每块输出顺序各自任意,拼接点处两路会对调(真实重叠窗 23 个中 8 处;构造真值
5~20s 每 6 样本 2~7 次)。改为:
  - ≤ ``_ONE_PASS_SEC`` 整段一次推理(官方解码函数、只放大 ``one_time_decode_length``)。官方训练截 2s,
    但构造真值实测一次推理 2~20s 无对调、质量不降(SI-SNRi 均值 16~20 dB);取 5s 覆盖重叠分离窗。
  - 更长:官方分块不变,每块拼接前用与上一块共有的 0.5s 比"直配 / 交叉"哪种更吻合(带符号内积和取大),
    交叉则本块两路对调再拼。实测对调减 2/3~3/4、不归零(重叠里一路无声时分不出),质量仍低于一次推理。
"""

from __future__ import annotations

import logging
import types
from pathlib import Path
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)
from ..base import BaseModel, load_local_first, models_dir


_ONE_PASS_SEC = 5.0     # 整段一次推理上限(秒);实测 ≤20s 可用,取 5s 覆盖重叠分离窗(检测区两侧各 1s)


def _decode_one(model, device, inputs: np.ndarray, args) -> list[np.ndarray]:
    """单条输入 [1, T] → 两路。≤ 一次推理上限走官方函数;更长走官方分块 + 块间通道对齐。"""
    from clearvoice.utils.decode import decode_one_audio_mossformer2_ss_16k  # type: ignore

    if inputs.shape[1] <= args.sampling_rate * args.one_time_decode_length:
        return decode_one_audio_mossformer2_ss_16k(model, device, inputs, args)
    win = int(args.sampling_rate * args.decode_window)
    stride = int(win * 0.75)
    give = (win - stride) // 2                                   # 每块两端弃掉的长度(同官方)
    t = inputs.shape[1]
    rms_in = float(np.sqrt(np.mean(inputs.astype("float64") ** 2)))
    if t < win + stride:                                         # 补零规则同官方
        inputs = np.concatenate([inputs, np.zeros((1, win + stride - t))], axis=1)
    elif (t - win) % stride != 0:
        inputs = np.concatenate([inputs, np.zeros((1, t - (t - win) // stride * stride))], axis=1)
    x = torch.from_numpy(np.float32(inputs)).to(device)
    T = x.shape[1]
    out = np.zeros((args.num_spks, T))
    prev, cur, n_fix = None, 0, 0
    while cur + win <= T:
        o = np.stack([z[0].detach().cpu().numpy() for z in model(x[:, cur:cur + win])]).astype("float64")
        if prev is not None:                                     # 与上一块共有的 win-stride 段比配对
            pa, pb = prev[:, stride:], o[:, :win - stride]
            if np.dot(pa[0], pb[1]) + np.dot(pa[1], pb[0]) > np.dot(pa[0], pb[0]) + np.dot(pa[1], pb[1]):
                o = o[::-1].copy()
                n_fix += 1
        if cur == 0:
            out[:, :win - give] = o[:, :-give]
        else:
            out[:, cur + give:cur + win - give] = o[:, give:-give]
        prev, cur = o, cur + stride
    if n_fix:
        logger.info("SS 分块解码 %.1fs:块间通道对调纠正 %d 处", t / args.sampling_rate, n_fix, extra={'layer': "ENGINES", 'component': "SpeechSeparationEngine"})
    return [out[i] / (np.sqrt(np.mean(out[i] ** 2)) + 1e-12) * rms_in for i in range(args.num_spks)]


def _decode(sm) -> list[np.ndarray]:
    """替换 ClearVoice ``SpeechModel.decode``(多说话人分支,结构同官方):逐条解码、截回原长、按说话人归并。"""
    outs = []
    for a in sm.data["audio"]:
        o = _decode_one(sm.model, sm.device, a, sm.args)
        outs.append([z[:sm.data["audio_len"]] for z in o])
    return [np.array([o[spk] for o in outs]) for spk in range(sm.args.num_spks)]


class SpeechSeparationEngine(BaseModel):
    """MossFormer2_SS_16K 语音分离引擎，固定输出 2 条说话人音轨。
    
    接口地址：engines.SpeechSeparationEngine
    
    输入（data 为 JSON 对象）：
      init：构造参数对象，可省略。
      kwargs：推理参数对象，按下方参数填写。
      args：位置参数数组，可省略；与 kwargs 对应同一套推理参数，不重复填写。
    
    构造参数（data.init）：
      device_id：Optional[int]；可省略，默认 None。
    
    推理参数（data.kwargs）：
      mixture：Path；必填。
      output_dir：Path；必填。
      可接收额外关键字参数，具体行为见本引擎说明。
    
    参数与结果说明：
    将混合人声分离为 2 条独立音轨。
    
    Args:
        mixture:    混合人声 wav 路径
        output_dir: 输出目录根（clearvoice 实际写入 output_dir/MossFormer2_SS_16K/）
    
    Returns:
        {"tracks": [Path, Path], "sample_rate": int}
    
    返回值：
      dict
      普通值直接返回；图像、数组和张量返回引擎域文件引用，可传给后续引擎还原。
    
    执行约定：
      本域内串行完成加载、推理和资源释放；失败返回 execution_failed。
      call_id 可选，用于业务调用去重与取消；不传时采用内核 message_id。
      job_id、attempt、step 为可选审计字段。模型依赖与权重在实际调用时检查。
    """
    HEAVY_INFERENCE = True   # 载权重上 GPU:任意域可调用(执行槽串行)
    ENV = 'hf4-media'

    # 注:clearvoice/MossFormer2 内部有张量未跟 device_id 走,**同进程多线程双卡**会
    # "tensors on cuda:0 and cuda:1"。故不可线程并发——map_concurrent 已改**纯进程级**
    # (每卡独立进程,current-device 各自独立),此坑不再触发,无需特殊标记。

    _MODEL_NAME  = "MossFormer2_SS_16K"
    _SAMPLE_RATE = 16000

    def __init__(self, device_id: Optional[int] = None) -> None:
        super().__init__()
        self.model_name = self._MODEL_NAME
        if device_id is not None:
            self.device = f"cuda:{device_id}" if device_id >= 0 else "cpu"

    # ── 加载 ──────────────────────────────────────────────────────────────────

    def _load_impl(self, device_id: Optional[str] = None) -> None:
        import os
        from pathlib import Path

        from clearvoice import ClearVoice  # type: ignore

        # ClearVoice 把 checkpoint 写死为 CWD 相对 `checkpoints/<model>`、无路径钩子,且**构造即下载**
        # (网络类 __init__ 内 load_model → snapshot_download)——无视 models_dir/GCP_MODELS_DIR/HF。
        # 故构造前把该相对目录**符号链**到统一权重根 models_dir(),让下载/读取落进共享 checkpoints/
        # (复用现有权重、不散落到各变体 CWD)。CWD 恰为权重根父目录时(本地/CWD==models_dir)自动跳过。
        _shared = (models_dir() / self._MODEL_NAME).resolve()
        _local = (Path("checkpoints") / self._MODEL_NAME).absolute()
        self._ensure_weights(_shared)      # 权重必须先到位：见 _ensure_weights 里的说明
        if _local != _shared:
            _shared.mkdir(parents=True, exist_ok=True)
            _local.parent.mkdir(parents=True, exist_ok=True)
            if _local.is_symlink() and not _local.exists():
                old_target = os.readlink(_local)
                replacement = _local.with_name(_local.name + '.next')
                os.symlink(_shared, replacement)
                os.replace(replacement, _local)
                logger.info('修复失效的权重链接 %s: %s → %s', _local, old_target, _shared, extra={'layer': 'ENGINES', 'component': 'SpeechSeparationEngine'})
            elif not _local.exists():
                os.symlink(_shared, _local)
            elif _local.resolve() != _shared:
                if _local.is_dir() and not any(_local.iterdir()):
                    # 上次失败可能留下一个空目录（ClearVoice 会先 makedirs）。空目录是"没权重"，
                    # 不是"配置冲突"——清掉重建链接，别让它把引擎永久卡死。
                    _local.rmdir()
                    os.symlink(_shared, _local)
                    logger.info('清理空的权重残留目录并重建链接 %s → %s', _local, _shared, extra={'layer': 'ENGINES', 'component': 'SpeechSeparationEngine'})
                else:
                    raise RuntimeError(f'ClearVoice 权重目录与共享根不一致: {_local} → {_local.resolve()}')

        # 本地优先:检查点齐则离线构造;缺/坏才联网构造(ClearVoice 构造内自行 snapshot_download 补齐)
        self.model = load_local_first(
            lambda: ClearVoice(task="speech_separation", model_names=[self._MODEL_NAME]),
            fetch=lambda: self._ensure_weights(_shared, force=True),
            verify=self._verify_loaded,
            desc=f"ClearVoice {self._MODEL_NAME}")
        # ClearVoice 自己靠 `nvidia-smi`(get_free_gpu)选卡:systemd 服务 PATH 不含 WSL 的
        # /usr/lib/wsl/lib 时找不到 nvidia-smi → 静默 return None → **退 CPU**(生产实测:GPU 0%、
        # CPU 100%);且它挑"最空卡"不认基类/并发钉的卡。故此处**强制**每个 SpeechModel 到
        # self.device(map_concurrent 每卡一 worker 钉的卡),绕开 nvidia-smi、钉正确的卡——
        # 网络懒加载按 m.device 上卡、decode 也用 m.device 摆输入,内部 use_cuda 一并置 1。
        dev_str = str(device_id) if device_id not in (None, "") else str(self.device)
        if dev_str and dev_str != "cpu":
            dev = torch.device(dev_str)
            for m in getattr(self.model, "models", []):
                m.device = dev
                if getattr(m, "args", None) is not None:
                    m.args.use_cuda = 1
                if getattr(m, "model", None) is not None:   # 已急加载则一并搬卡(懒加载则 None,后续按 m.device 上卡)
                    m.model.to(dev)
        for m in getattr(self.model, "models", []):         # 解码换成"一次推理上限 5s + 块间通道对齐"(见模块文档)
            m.args.one_time_decode_length = _ONE_PASS_SEC
            m.decode = types.MethodType(_decode, m)
        self._model_source     = f"clearvoice/{self._MODEL_NAME}"
        self._model_cache_path = str((models_dir() / "hf_cache").resolve())

    # ── 权重 ──────────────────────────────────────────────────────────────────

    _WEIGHT_MARKER = 'last_best_checkpoint'

    def _ensure_weights(self, shared, *, force: bool = False) -> None:
        """确保 ClearVoice 权重就位（这一步必须在 hf_offline() 之外做）。

        为什么不能交给 ClearVoice 自己下载：它的 ``download_model`` 是

            try:     snapshot_download(repo_id=..., local_dir=...)
            except:  return False                      # 裸 except，真因丢弃

        ``load_local_first`` 的本地尝试跑在 ``hf_offline()`` 里，离线模式下 snapshot_download
        直接被拒 → 上面吞掉 → ``load_model`` 只 print 一行 warning 就 return，构造"成功"但模型
        为空；于是上层认为本地载入成功，联网兜底永远轮不到。所以下载由我们显式做，失败要带原因。
        """
        from pathlib import Path

        shared = Path(shared)
        shared.mkdir(parents=True, exist_ok=True)
        marker = shared / self._WEIGHT_MARKER
        if marker.is_file() and not force:
            return
        from huggingface_hub import snapshot_download
        logger.info('下载权重 %s → %s', self._MODEL_NAME, shared,
                    extra={'layer': 'ENGINES', 'component': 'SpeechSeparationEngine'})
        try:
            snapshot_download(repo_id=f'alibabasglab/{self._MODEL_NAME}', local_dir=str(shared))
        except Exception as exc:  # noqa: BLE001 — 下载失败要给可执行的提示
            raise RuntimeError(
                f'ClearVoice {self._MODEL_NAME} 权重下载失败: {exc!r}；权重根 {shared}。'
                f'可联网手动补齐：snapshot_download(repo_id="alibabasglab/{self._MODEL_NAME}", '
                f'local_dir=r"{shared}")') from exc
        if not marker.is_file():
            raise RuntimeError(f'ClearVoice {self._MODEL_NAME} 权重不完整：下载后仍缺 {marker}')

    @staticmethod
    def _verify_loaded(model) -> None:
        """构造"成功"不等于权重在：ClearVoice 缺权重时会静默返回空模型。"""
        models = getattr(model, 'models', None)
        if not models:
            raise RuntimeError('ClearVoice 返回空模型列表（权重未载入）')
        inner = getattr(models[0], 'model', None)
        if inner is None:
            raise RuntimeError('ClearVoice 模型对象未载入权重')

    # ── 推理 ──────────────────────────────────────────────────────────────────

    def _infer_impl(
        self,
        mixture: Path,
        output_dir: Path | None = None,
        output_paths: list | None = None,
        output_format: str | None = None,
        **_kwargs,
    ) -> dict:
        """将混合人声分离为 2 条独立音轨。

        Args:
            mixture:    混合人声 wav 路径
            output_dir: 输出目录根（clearvoice 实际写入 output_dir/MossFormer2_SS_16K/）

        Returns:
            {"tracks": [Path, Path], "sample_rate": int}
        """
        mixture    = Path(mixture)
        temp_work = output_dir is None
        if temp_work:
            import tempfile
            output_dir = Path(tempfile.mkdtemp(prefix='ss-'))
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if not mixture.exists():
            raise FileNotFoundError(f"SS: 混合音频不存在 {mixture}")

        self._infer_progress_hint = "MossFormer2 分离"
        # online_write=True：让 clearvoice 自己写文件，避免 soundfile 格式识别问题
        # 输出路径：output_dir/MossFormer2_SS_16K/{stem}_s1.wav, {stem}_s2.wav
        self.model(
            input_path=str(mixture),
            online_write=True,
            output_path=str(output_dir),
        )

        sub_dir = output_dir / self._MODEL_NAME
        stem = mixture.stem
        track_paths: list[Path] = []
        for spk_idx in range(1, 3):   # clearvoice 命名：_s1, _s2
            p = sub_dir / f"{stem}_s{spk_idx}.wav"
            if not p.exists():
                raise FileNotFoundError(f"SS: 分离输出不存在 {p}")
            track_paths.append(p)
        if output_paths is not None:
            if len(output_paths) != len(track_paths):
                raise ValueError(f"SS: output_paths needs {len(track_paths)} tracks, got {len(output_paths)}")
            if output_format and str(output_format).lower() != "wav":
                raise ValueError("SpeechSeparationEngine only writes wav")
            moved: list[Path] = []
            for src, dst in zip(track_paths, output_paths):
                dst = Path(dst)
                dst.parent.mkdir(parents=True, exist_ok=True)
                src.replace(dst)
                moved.append(dst)
            track_paths = moved
        if temp_work:
            import shutil
            shutil.rmtree(output_dir, ignore_errors=True)
            # logger.info(
            #     "SS 轨道 s%d: %s", spk_idx, p.name,
            #     layer="ENGINES", component="SpeechSeparationEngine",
            # )

        return {"tracks": track_paths, "sample_rate": self._SAMPLE_RATE}

    # ── 上下文 ────────────────────────────────────────────────────────────────

    def _get_inference_context(self):
        return torch.no_grad()

