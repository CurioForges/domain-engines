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


def _split_action_block(block: str) -> list[str]:
    """Separate adjacent calls without splitting delimiters inside their strings."""
    actions = []
    pos = 0
    while pos < len(block):
        while pos < len(block) and block[pos].isspace():
            pos += 1
        if pos == len(block):
            break
        start = pos
        match = re.match(r"[A-Za-z_]\w*\s*\(", block[pos:])
        if not match:
            return [block]
        pos += match.end()
        depth, quote, escaped = 1, None, False
        while pos < len(block) and depth:
            char = block[pos]
            if quote:
                if escaped:
                    escaped = False
                elif char == "\\":
                    escaped = True
                elif char == quote:
                    quote = None
            elif char in "'\"":
                quote = char
            elif char == "(":
                depth += 1
            elif char == ")":
                depth -= 1
            pos += 1
        if depth:
            return [block]
        actions.append(block[start:pos])
    return actions or [block]


def parse_prediction(prediction: str, width: int, height: int) -> list[dict]:
    """调用锁定的官方 Python 解析器；校验后原样返回，不混入 Desktop TS 字段。"""
    action_parser = _official_parser()

    if width <= 0 or height <= 0:
        raise ValueError("截图尺寸必须为正数")
    # The locked official parser selects the last "Action: " block. Preserve
    # every block in model order, still delegating each block to that parser.
    blocks = re.split(r"(?m)^[ \t]*Action:[ \t]*", prediction)
    if len(blocks) < 2 or any(not block.strip() for block in blocks[1:]):
        raise ValueError("UI-TARS 输出缺少非空 Action 块")
    parsed = []
    for block in blocks[1:]:
        for action in _split_action_block(block):
            parsed.extend(action_parser.parse_action_to_structure_output(
                blocks[0] + "Action: " + action.strip(), factor=1000,
                origin_resized_height=height, origin_resized_width=width,
                model_type="qwen25vl", min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS,
            ))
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

    init: 无硬件参数；视觉编码与语言生成分阶段加载，语言阶段按可见 GPU 实时显存均衡分片。
    kwargs: instruction 必填；screenshot/screenshot_base64 二选一；history、scale_factor 可选；生成预算由语言引擎自动计算。
    返回 prediction、parsedPredictions、screenContext、model、revision；见本目录 README.md。
    """
    HEAVY_INFERENCE = True
    MULTI_STAGE = True
    ENV = 'hf4-media'
    VRAM_GB = 0.0  # 编排器不载权重；显存由视觉/语言子引擎分别检查。
    DEPRECATED = "发布域视觉已改用 UIVenusEngine（Fara 为备选）；UI-TARS 两段编排保留作参考实现，新代码不要再用"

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
        if len(positional) > 4:
            positional[4] = image_summary(positional[4])
        return super()._describe_infer(tuple(positional), safe)

    def __init__(self) -> None:
        super().__init__()
        self.device_ids = None
        self.model_name = MODEL_ID

    def _load_impl(self, device_id: str | None = None) -> None:
        official_prompt("")
        _official_parser()
        os.environ["HF_XET_CACHE"] = str((models_dir() / "hf_cache" / "xet").resolve())
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor

        if not torch.cuda.is_available():
            raise RuntimeError("UI-TARS 原生 GPU 引擎需要 CUDA")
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
        self.processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True,
                                                       min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, use_fast=False)
        # The orchestrator loads each phase only when its inputs are available.
        self.model = True
        self._model_source = f"{MODEL_ID}@{MODEL_REVISION}"
        self._model_cache_path = snapshot

    def _infer_impl(self, instruction: str, screenshot: str | None = None, history: list[dict] | None = None,
                    scale_factor: float = 1.0,
                    screenshot_base64: str | None = None) -> dict:
        import torch

        if not isinstance(instruction, str) or not instruction.strip():
            raise ValueError("instruction 不能为空")
        if history is not None and not isinstance(history, list):
            raise ValueError("history 必须为列表")
        for item in history or []:
            if (not isinstance(item, dict) or not isinstance(item.get("prediction"), str)
                    or not item["prediction"].strip()):
                raise ValueError("history 每项必须包含 screenshot 路径和非空 prediction 文本")
        prompt = official_prompt(instruction)
        messages = []
        user_content = [{"type": "text", "text": prompt}]
        images = []
        for item in [*(history or []), {"instruction": instruction, "screenshot": screenshot, "screenshot_base64": screenshot_base64}]:
            if item.get("instruction"):
                if "prediction" in item:
                    user_content.append({"type": "text", "text": "\n此前一轮的目标（历史记录）：\n"})
                user_content.append({"type": "text", "text": item["instruction"]})
            image = read_screenshot(item)
            images.append(image)
            user_content.append({"type": "image", "image": image})
            messages.append({"role": "user", "content": user_content})
            if "prediction" in item:
                messages.append({"role": "assistant", "content": _history_prediction(item["prediction"])})
                user_content = []
                if item.get("execution_feedback"):
                    user_content.append({"type": "text", "text": item["execution_feedback"]})
        width, height = images[-1].size
        if not math.isfinite(scale_factor) or scale_factor <= 0:
            raise ValueError("scale_factor 必须为正数")
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[text], images=images, padding=True, return_tensors="pt")
        from .vision import UITarsVisionEngine
        from .language import UITarsLanguageEngine
        with UITarsVisionEngine() as vision:
            features = vision.infer(pixel_values=batch['pixel_values'], image_grid_thw=batch['image_grid_thw'])
        # Exiting the child context reaps its process and releases all visual weights before language loading.
        with UITarsLanguageEngine() as language:
            result = language.infer(features=features, inputs=dict(batch))
        generated, eos_ids = result['generated'], set(result['eos_ids'])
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
