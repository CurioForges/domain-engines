"""UI-TARS-1.5-7B：截图和局部目标 → 官方解析器有序动作序列。"""
from __future__ import annotations

import ast
import base64
import io
import hashlib
import importlib.metadata
import json
import math
import os
import re
from pathlib import Path

from ...base import BaseModel, models_dir

MODEL_ID = "ByteDance-Seed/UI-TARS-1.5-7B"
MODEL_REVISION = "683d002dd99d8f95104d31e70391a39348857f4e"
MIN_PIXELS = 100 * 28 * 28
MAX_PIXELS = 16384 * 28 * 28
OFFICIAL_REVISION = "d9dedaf620a2f5776b26f944268f180ef08c6b82"
PARSER_SHA256 = "eb17c4109bbd775c195f20e548f2fa5c18cd491f947017b59554ec740c0cd275"
PROMPT_SHA256 = "971aa37710b9e452c006df25d6ad23084afd16b4342a97f37153cb3d0613c91e"
ACTION_PARAMS = {
    "click": {"start_box"}, "left_double": {"start_box"},
    "right_single": {"start_box"}, "drag": {"start_box", "end_box"},
    "hotkey": {"key"}, "type": {"content"},
    "scroll": {"start_box", "direction"}, "wait": set(),
    "finished": {"content"},
}


def read_screenshot(item: dict):
    """校验单帧字节预算与像素预算；返回独立 RGB 图像，不加载模型。"""
    from PIL import Image

    if not isinstance(item, dict) or bool(item.get("screenshot")) == bool(item.get("screenshot_base64")):
        raise ValueError("每帧 screenshot/screenshot_base64 必须且只能提供一个")
    image_source = item.get("screenshot")
    if item.get("screenshot_base64"):
        encoded = item["screenshot_base64"]
        if not isinstance(encoded, str) or len(encoded) > 2796204:
            raise ValueError("screenshot_base64 超过 2 MiB 图像预算")
        decoded = base64.b64decode(encoded, validate=True)
        if len(decoded) > 2 * 1024 * 1024:
            raise ValueError("截图超过 2 MiB")
        image_source = io.BytesIO(decoded)
    elif not isinstance(image_source, str):
        raise ValueError("screenshot 必须是路径字符串")
    with Image.open(image_source) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("截图像素超过模型预算")
        return source.convert("RGB")


def official_prompt(instruction: str) -> str:
    """同一官方提交 data/test_messages.json 的原始模板，只替换任务正文。"""
    prompt = Path(__file__).with_name("computer_use.txt").read_text()
    if hashlib.sha256(prompt.encode()).hexdigest() != PROMPT_SHA256:
        raise RuntimeError("UI-TARS 1.5 官方 Prompt 文件校验失败")
    return prompt + instruction


def _history_prediction(prediction: str) -> str:
    """沿用同一提交 README_deploy.md 的 add_box_token 处理历史动作。"""
    if "Action: " in prediction and "start_box=" in prediction:
        suffix = prediction.split("Action: ")[0] + "Action: "
        actions = prediction.split("Action: ")[1:]
        processed = []
        for action in actions:
            action = action.strip()
            coordinates = re.findall(r"(start_box|end_box)='\((\d+),\s*(\d+)\)'", action)
            for kind, x, y in coordinates:
                action = action.replace(f"{kind}='({x},{y})'",
                                        f"{kind}='<|box_start|>({x},{y})<|box_end|>'")
            processed.append(action)
        return suffix + "\n\n".join(processed)
    return prediction


def _official_parser():
    from ui_tars import action_parser

    if (importlib.metadata.version("ui-tars") != "0.1.4"
            or hashlib.sha256(Path(action_parser.__file__).read_bytes()).hexdigest() != PARSER_SHA256):
        raise RuntimeError("UI-TARS 1.5 官方解析器版本/文件校验失败")
    return action_parser


def parse_prediction(prediction: str, width: int, height: int) -> list[dict]:
    """调用锁定的官方 Python 解析器；校验后原样返回，不混入 Desktop TS 字段。"""
    action_parser = _official_parser()

    if width <= 0 or height <= 0:
        raise ValueError("截图尺寸必须为正数")
    parsed = action_parser.parse_action_to_structure_output(
        prediction, factor=1000, origin_resized_height=height,
        origin_resized_width=width, model_type="qwen25vl",
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
    )
    if not 1 <= len(parsed) <= 64:
        raise ValueError(f"UI-TARS 动作序列长度必须为 1–64，实际 {len(parsed)}")
    for action in parsed:
        kind, inputs = action["action_type"], dict(action["action_inputs"])
        if kind not in ACTION_PARAMS or set(inputs) - ACTION_PARAMS[kind]:
            raise ValueError(f"UI-TARS 动作或参数不受支持：{kind} {list(inputs)}")
        required = ACTION_PARAMS[kind] if kind != "finished" else set()
        if required - set(inputs):
            raise ValueError(f"UI-TARS 动作缺参数：{kind} {required - set(inputs)}")
        for key in ("start_box", "end_box"):
            if key not in inputs:
                continue
            box = ast.literal_eval(inputs[key])
            if (not isinstance(box, (list, tuple)) or len(box) != 4
                    or any(isinstance(v, bool) or not isinstance(v, (int, float))
                           or not math.isfinite(v) or not 0 <= v <= 1 for v in box)
                    or box[0] > box[2] or box[1] > box[3]):
                raise ValueError(f"UI-TARS {key} 非法：{box!r}")
        if kind == "scroll" and inputs["direction"] not in {"up", "down", "left", "right"}:
            raise ValueError("UI-TARS scroll.direction 非法")
        if kind == "hotkey" and not 1 <= len(inputs["key"].split()) <= 3:
            raise ValueError("UI-TARS hotkey 需 1–3 个按键")
    return parsed


class UITarsEngine(BaseModel):
    """engines.UITarsEngine：UI-TARS 原生模型 + 官方动作解析器。

    init: device_ids 可选 GPU 编号数组；不传则单卡。
    kwargs: instruction 必填；screenshot/screenshot_base64 二选一；history、scale_factor、max_new_tokens 可选。
    返回 prediction、parsedPredictions、screenContext、model、revision；见本目录 README.md。
    """
    HEAVY_INFERENCE = True
    ENV = 'hf4-media'
    VRAM_GB = 20.0  # bf16 参数约 16.58 GB + 推理余量，禁止在单张 16GB 卡复制实例。

    def _describe_infer(self, args: tuple, kwargs: dict) -> str:
        """图像只记长度及摘要，避免二进制base64被作为文本日志复制。"""
        def image_summary(value):
            if not isinstance(value, str):
                return f"<image:{type(value).__name__}>"
            digest = hashlib.sha256(value.encode("utf-8")).hexdigest()
            return f"<image:chars={len(value)},sha256={digest}>"

        safe = dict(kwargs)
        if "screenshot_base64" in safe:
            safe["screenshot_base64"] = image_summary(safe["screenshot_base64"])
        positional = list(args)
        if len(positional) > 5:
            positional[5] = image_summary(positional[5])
        return super()._describe_infer(tuple(positional), safe)

    def __init__(self, device_ids: list[int] | None = None) -> None:
        super().__init__()
        if device_ids is not None and (not isinstance(device_ids, list) or not device_ids or len(set(device_ids)) != len(device_ids)
                or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in device_ids)):
            raise ValueError("device_ids 必须为不重复的非负 GPU 编号数组")
        self.device_ids = device_ids
        self.model_name = MODEL_ID

    def _load_impl(self, device_id: str | None = None) -> None:
        official_prompt("")
        _official_parser()
        os.environ["HF_XET_CACHE"] = str((models_dir() / "hf_cache" / "xet").resolve())
        import torch
        from huggingface_hub import snapshot_download
        from accelerate import init_empty_weights, infer_auto_device_map
        from transformers import AutoConfig, AutoProcessor, Qwen2_5_VLForConditionalGeneration

        if not torch.cuda.is_available():
            raise RuntimeError("UI-TARS 原生 GPU 引擎需要 CUDA")
        selected = self.device_ids or [torch.device(device_id or self.device).index or 0]
        cache = str((models_dir() / "hf_cache").resolve())
        from huggingface_hub.errors import LocalEntryNotFoundError
        download_args = dict(repo_id=MODEL_ID, revision=MODEL_REVISION, cache_dir=cache,
                             allow_patterns=["*.json", "*.safetensors", "merges.txt", "vocab.json"])
        try:
            snapshot = snapshot_download(**download_args, local_files_only=True)
            required = ["config.json", "tokenizer.json", "tokenizer_config.json", "preprocessor_config.json",
                        "chat_template.json", "special_tokens_map.json", "added_tokens.json", "vocab.json", "merges.txt"]
            cached_index = json.loads((Path(snapshot) / "model.safetensors.index.json").read_text())
            if any(not (Path(snapshot) / name).is_file() for name in [*required, *set(cached_index["weight_map"].values())]):
                snapshot = snapshot_download(**download_args)
        except LocalEntryNotFoundError:
            snapshot = snapshot_download(**download_args)
        except FileNotFoundError:
            snapshot = snapshot_download(**download_args)
        dtype = torch.bfloat16 if all(torch.cuda.get_device_capability(i)[0] >= 8 for i in selected) else torch.float16
        # 发布文件为 FP32；按官方 config 的 bf16 推理，不能把磁盘字节数当显存需求。
        with init_empty_weights():
            empty = Qwen2_5_VLForConditionalGeneration(AutoConfig.from_pretrained(snapshot, local_files_only=True))
            empty.tie_weights()
        element_size = torch.tensor([], dtype=dtype).element_size()
        weight_bytes = sum(p.numel() * element_size for p in empty.parameters())
        weight_bytes += sum(b.numel() * b.element_size() for b in empty.buffers())
        # 下载可能耗时很久，在真正加载前重新读取实时显存，不能复用下载前的快照。
        free = {i: torch.cuda.mem_get_info(i)[0] for i in selected}
        # 按目标精度的参数/缓冲字节数预算；每卡保留 1.5 GiB 给视觉输入/激活/KV cache。
        budget = {i: max(0, n - int(1.5 * 1024**3)) for i, n in free.items()}
        if sum(budget.values()) < weight_bytes + 1024**3:
            raise RuntimeError(f"UI-TARS 显存不足，未加载权重；free_bytes={free}，"
                               f"weight_bytes={weight_bytes}")
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                                       min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, use_fast=False)
        if len(selected) == 1:
            mapping = {"": selected[0]}
        else:
            mapping = infer_auto_device_map(empty, max_memory={**budget, "cpu": 0}, dtype=dtype,
                                            no_split_module_classes=empty._no_split_modules)
            if any(v in {"cpu", "disk"} for v in mapping.values()):
                raise RuntimeError("UI-TARS 所选 GPU 无法容纳完整模型，拒绝隐式 CPU/disk 卸载")
        del empty
        self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            snapshot, torch_dtype=dtype, device_map=mapping,
            attn_implementation="sdpa", local_files_only=True, use_safetensors=True,
        ).eval()
        self._model_source = f"{MODEL_ID}@{MODEL_REVISION}"
        self._model_cache_path = snapshot

    def _infer_impl(self, instruction: str, screenshot: str | None = None, history: list[dict] | None = None,
                    scale_factor: float = 1.0, max_new_tokens: int = 512,
                    screenshot_base64: str | None = None) -> dict:
        import torch

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction 不能为空")
        if not isinstance(max_new_tokens, int) or isinstance(max_new_tokens, bool) or not 1 <= max_new_tokens <= 2048:
            raise ValueError("max_new_tokens 必须为 1–2048")
        if history is not None and (not isinstance(history, list) or len(history) > 5):
            raise ValueError("history 最多 5 项")
        for item in history or []:
            if (not isinstance(item, dict) or not isinstance(item.get("prediction"), str)
                    or not item["prediction"].strip()):
                raise ValueError("history 每项必须包含 screenshot 路径和非空 prediction 文本")
        prompt = official_prompt(instruction)
        messages = [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
        images = []
        for item in [*(history or []), {"screenshot": screenshot, "screenshot_base64": screenshot_base64}]:
            image = read_screenshot(item)
            images.append(image)
            messages.append({"role": "user", "content": [{"type": "image", "image": image}]})
            if "prediction" in item:
                messages.append({"role": "assistant", "content": _history_prediction(item["prediction"])})
        width, height = images[-1].size
        if not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("scale_factor 必须为正数")
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        batch = batch.to(self.model.get_input_embeddings().weight.device)
        with torch.inference_mode():
            generated = self.model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False)
        eos = self.model.generation_config.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        eos_ids.add(self.processor.tokenizer.eos_token_id)
        prediction = self.processor.batch_decode(
            generated[:, batch["input_ids"].shape[1]:], skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )[0]
        if generated[0, -1].item() not in eos_ids:
            raise ValueError(f"UI-TARS 生成未正常结束，拒绝执行截断动作；prediction={prediction!r}")
        try:
            parsed = parse_prediction(prediction, width, height)
        except (ValueError, AssertionError, TypeError, SyntaxError) as exc:
            raise ValueError(f"UI-TARS 官方解析/动作校验失败：{exc}; prediction={prediction!r}") from exc
        return {"model": MODEL_ID, "revision": MODEL_REVISION, "prediction": prediction,
                "contract": {"officialRevision": OFFICIAL_REVISION, "parser": "ui-tars==0.1.4",
                             "promptSha256": PROMPT_SHA256},
                "parsedPredictions": parsed,
                "screenContext": {"width": width, "height": height, "scaleFactor": scale_factor}}

    def _release_resources(self) -> None:
        self.model = None
        self.processor = None
