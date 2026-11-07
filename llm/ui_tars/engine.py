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
