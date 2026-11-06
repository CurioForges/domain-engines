"""Shared Qwen3.5 GUI loading and inference; native protocols stay with each engine."""
import logging
import os
from abc import abstractmethod

from domains.engines.base import BaseModel, load_local_first, models_dir
from .ui_tars.engine import read_screenshot
from .ui_tars.stage_common import generation_budget, memory_budget
logger = logging.getLogger(__name__)


def frame_messages(instruction, current, history, system, read_image=read_screenshot,
                   feedback_text=lambda text: text):
    """Keep every screenshot, original response, task and actual execution receipt.

    每个观测块用**同一个标签**（不再按"当前/历史"改写）：这样下一轮的 prompt 是上一轮的严格追加，
    引擎才能复用前缀缓存（混合注意力状态无法截断，只支持严格前缀）。
    """
    messages = [{'role': 'system', 'content': system}]
    previous_feedback = None
    for item in [*(history or []), current]:
        content = []
        if previous_feedback:
            content.append({'type': 'text', 'text': feedback_text(previous_feedback)})
        content.append({'type': 'image', 'image': read_image(item)})
        content.append({'type': 'text', 'text': 'Task:\n' + item.get('instruction', instruction)})
        messages.append({'role': 'user', 'content': content})
        if 'prediction' in item:
            messages.append({'role': 'assistant', 'content': item['prediction']})
            previous_feedback = item.get('execution_feedback')
    return messages


class Qwen35GuiEngine(BaseModel):
    """Common GPU runtime, not a standalone registered engine."""

    # 生成预算上限：典型 GUI 动作在 500 token 内收尾；但真实页面上下文会写出 1000+ token 的推理，
    # 上限太小会把 <action> 截掉导致解析失败。默认 2048，可用环境变量覆盖。
    MAX_NEW_TOKENS = int(os.environ.get('ATELIER_GUI_MAX_NEW_TOKENS', '2048'))

    @abstractmethod
    def _messages_for(self, instruction, current, history, system=None):
        pass

    @abstractmethod
    def _parse_prediction(self, prediction):
        pass

    def _describe_infer(self, args, kwargs):
        safe = dict(kwargs)
        if 'screenshot_base64' in safe:
            safe['screenshot_base64'] = '<image>'
        return super()._describe_infer(args, safe)

    def _load_impl(self, device_id=None):
        import torch
        from huggingface_hub import snapshot_download
        from transformers import AutoProcessor, Qwen3_5ForConditionalGeneration
        from .fara.attention import register_attention
        attention = register_attention()
        source = dict(repo_id=self.MODEL_ID, revision=self.MODEL_REVISION,
                      cache_dir=str(models_dir() / 'hf_cache'),
                      allow_patterns=['*.json', '*.txt', '*.jinja', '*.safetensors'])

        def load():
            snapshot = snapshot_download(**source, local_files_only=True)
            processor = AutoProcessor.from_pretrained(snapshot, local_files_only=True)
            model = Qwen3_5ForConditionalGeneration.from_pretrained(snapshot,
                local_files_only=True, dtype=torch.bfloat16, device_map='balanced',
                max_memory={**memory_budget(torch), 'cpu': 0},
                attn_implementation=attention).eval()
            return processor, model, snapshot

        self.processor, self.model, snapshot = load_local_first(load,
            fetch=lambda: snapshot_download(**source), desc=self.MODEL_ID)
        self._model_source = self.MODEL_ID + '@' + self.MODEL_REVISION
        self._model_cache_path = snapshot

    def _infer_impl(self, instruction, screenshot=None, history=None, scale_factor=1,
                    screenshot_base64=None, prefix_cache=True, system=None):
        import torch
        current = {'instruction': instruction, 'screenshot': screenshot, 'screenshot_base64': screenshot_base64}
        image = read_screenshot(current)
        messages = self._messages_for(instruction, current, history, system=system)
        device = self.model.get_input_embeddings().weight.device
        inputs = self.processor.apply_chat_template(messages, tokenize=True,
            add_generation_prompt=True, return_dict=True, return_tensors='pt')
        inputs = {key: (value.to(device) if hasattr(value, 'to') else value) for key, value in inputs.items()}
        config = self.model.config.text_config
        head_dim = getattr(config, 'head_dim', config.hidden_size // config.num_attention_heads)
        kv_bytes = {}
        for layer in self.model.model.language_model.layers:
            if layer.block_type == 'full_attention':
                for projection in (layer.self_attn.k_proj, layer.self_attn.v_proj):
                    index = projection.weight.device.index
                    kv_bytes[index] = kv_bytes.get(index, 0) + config.num_key_value_heads * head_dim * projection.weight.element_size()
        ids = inputs['input_ids'][0].tolist()
        mm = inputs.get('mm_token_type_ids')
        grids = inputs.get('image_grid_thw')
        prefix = getattr(self, '_prefix', None) if prefix_cache else None
        plan = None
        if prefix is not None:
            try:
                plan, reason = self._reuse_plan(prefix, inputs)
            except Exception as error:  # noqa: BLE001 - 缓存计划失败不影响推理
                self.sdk_logger_warning(f'前缀缓存计划失败，回退整段重算：{type(error).__name__} {error}')
                plan, reason = None, str(error)
                self._prefix = None
            if plan is None:
                self.sdk_logger_info(f'前缀不匹配，整段重算（{reason}）')
                self._prefix = None
        length = len(plan['ids']) if plan else len(ids)
        budget = generation_budget(config.max_position_embeddings, length,
            kv_bytes, {index: torch.cuda.mem_get_info(index)[0] for index in kv_bytes})
        budget = min(int(budget), max(1, int(self.MAX_NEW_TOKENS)))
        with torch.inference_mode():
            if plan is not None and prefix_cache and prefix['cache'] is not None:
                try:
                    generated, cache, covered = self._decode_cached(plan, prefix['cache'], budget)
                    prev = (plan['grids'].shape[0] if plan['grids'] is not None else 0) \
                        - (plan['image_grid_thw'].shape[0] if plan['image_grid_thw'] is not None else 0)
                    new = plan['image_grid_thw'].shape[0] if plan['image_grid_thw'] is not None else 0
                    self.sdk_logger_info(
                        f'前缀缓存命中：复用 {plan["start"]} tokens，新增 {len(plan["ids"]) - plan["start"]} tokens'
                        f'（跳过 {prev} 张历史截图，仅编码 {new} 张）')
                except Exception as error:  # noqa: BLE001 - 缓存路径失败不影响推理：清空后整段重算
                    self.sdk_logger_warning(f'前缀缓存失效，回退整段重算：{type(error).__name__} {error}')
                    generated, cache, covered = self._decode_full(self._fed_inputs(plan, device), budget)
            elif plan is not None:
                # 拼接后的 fed 序列，但不复用 KV：整段重算（供 prefix_cache=False 对照，输出应与缓存路径逐 token 一致）。
                generated, cache, covered = self._decode_full(self._fed_inputs(plan, device), budget)
            else:
                generated, cache, covered = self._decode_full(inputs, budget)
        # 记录实际喂进去的整段序列（渲染前缀 + 生成 token），作为下一轮拼接与严格前缀比较的基准。
        try:
            if cache is not None and covered:
                marker, end_id = self._prefix_markers()
                fed = plan['ids'] if plan else ids
                fed_mm = plan['mm'] if plan else (mm[0].tolist() if mm is not None else [0] * len(ids))
                fed_grids = plan['grids'] if plan else grids
                fed_pixels = plan['pixels'] if plan else inputs.get('pixel_values')
                heads_all = self._marker_heads(ids, marker)
                head = heads_all[-1] if heads_all else None
                tail = self._trim_tail(generated, end_id)
                fed_ids = fed + tail
                fed_mm_full = fed_mm + [0] * len(tail)
                self._prefix = {'ids': fed_ids, 'rendered': ids, 'mm': fed_mm_full, 'grids': fed_grids,
                                'pixels': fed_pixels, 'cache': cache if prefix_cache else None,
                                'covered': min(covered, len(fed_ids)), 'head': head}
            else:
                self._prefix = None
        except Exception as error:  # noqa: BLE001 - 前缀记录失败不影响本轮结果
            self.sdk_logger_warning(f'前缀缓存记录失败（本轮结果仍有效）：{type(error).__name__} {error}')
            self._prefix = None
        prediction = self.processor.batch_decode(torch.tensor([generated], device=device),
            skip_special_tokens=True, clean_up_tokenization_spaces=False)[0]
        try:
            calls, actions = self._parse_prediction(prediction)
        except Exception:  # noqa: BLE001 - 保留原始输出片段，便于判断是截断还是格式错误
            self.sdk_logger_warning(f'模型输出无法解析（生成 {len(generated)} token，{len(prediction)} 字符）：尾部 {prediction[-200:]!r}')
            raise
        return {'prediction': prediction, 'nativeToolCalls': calls, 'parsedPredictions': actions,
                'protocol': self.PROTOCOL, 'model': self.MODEL_ID, 'revision': self.MODEL_REVISION,
                'screenContext': {'width': image.width, 'height': image.height, 'scaleFactor': scale_factor}}

    def sdk_logger_warning(self, message):
        logger.warning(message, extra={'layer': 'ENGINES', 'component': type(self).__name__})

    def sdk_logger_info(self, message):
        logger.info(message, extra={'layer': 'ENGINES', 'component': type(self).__name__})

    def _eos_ids(self):
        value = getattr(self.model.generation_config, 'eos_token_id', None)
        if value is None:
            value = self.processor.tokenizer.eos_token_id
        return set(value) if isinstance(value, (list, tuple, set)) else {int(value)}

    def _decode_full(self, inputs, budget):
        """整段 prefill + 贪心解码；返回 (生成的 token 列表, 缓存, 缓存覆盖的 token 数)。"""
        import torch
        outputs = self.model.generate(**inputs, do_sample=False, max_new_tokens=budget,
            logits_to_keep=1, use_cache=True, return_dict_in_generate=True)
        prompt = inputs['input_ids'].shape[1]
        generated = outputs.sequences[0, prompt:].tolist()
        cache = outputs.past_key_values
        covered = cache.get_seq_length() if cache is not None else 0
        return generated, cache, covered

    def _decode_cached(self, plan, cache, budget):
        """从缓存继续：只编码新增后缀（含新截图），位置用整段 mrope 切片。"""
        import torch
        outputs = self.model(input_ids=plan['input_ids'], position_ids=plan['position_ids'],
            past_key_values=cache, use_cache=True,
            pixel_values=plan['pixel_values'], image_grid_thw=plan['image_grid_thw'])
        cache = outputs.past_key_values
        eos = self._eos_ids()
        generated = []
        logits = outputs.logits[:, -1, :]
        next_pos = plan['next_pos']
        device = plan['input_ids'].device
        for _ in range(budget):
            token = int(logits.argmax(dim=-1))
            if token in eos:
                break
            generated.append(token)
            step = self.model(input_ids=torch.tensor([[token]], device=device),
                position_ids=torch.tensor([[[next_pos]]], device=device),
                past_key_values=cache, use_cache=True)
            cache = step.past_key_values
            logits = step.logits[:, -1, :]
            next_pos += 1
        return generated, cache, len(plan['ids']) + len(generated)

    def _positions(self, input_ids, mm, grids):
        import torch
        vision, _deltas = self.model.model.get_rope_index(input_ids, mm, image_grid_thw=grids)
        length = input_ids.shape[1]
        text = torch.arange(length, device=input_ids.device).view(1, 1, -1)
        return torch.cat([text, vision], dim=0)

    # ── 前缀缓存：会话内把上一轮已算好的 KV 直接接上，仅编码新增截图 ─────────

    _MARKER_STR = '<|im_start|>assistant\n'
    _END_STR = '<|im_end|>'

    def _prefix_markers(self):
        """<|im_start|>assistant\\n 与 <|im_end|> 的 token id（首次调用解析并校验）。"""
        cached = getattr(self, '_prefix_markers_cache', None)
        if cached is None:
            tokenizer = self.processor.tokenizer
            marker = tokenizer.encode(self._MARKER_STR, add_special_tokens=False)
            end = tokenizer.convert_tokens_to_ids(self._END_STR)
            if not marker or end in (None, tokenizer.unk_token_id):
                raise ValueError('词表缺少 assistant 边界 token，无法使用前缀缓存')
            cached = (marker, int(end))
            self._prefix_markers_cache = cached
        return cached

    @staticmethod
    def _marker_heads(ids, marker):
        size = len(marker)
        return [index for index in range(len(ids)) if ids[index:index + size] == marker]

    @staticmethod
    def _image_runs(mm):
        runs, previous = 0, None
        for value in mm:
            if value == 1 and previous != 1:
                runs += 1
            previous = value
        return runs

    def _suffix_images(self, inputs, runs):
        """后缀里新增的图片：pixel_values 每图占 prod(grid_thw) 行（不含 merge 收缩）。"""
        grids = inputs.get('image_grid_thw')
        pixels = inputs.get('pixel_values')
        if not runs or grids is None or not len(grids):
            return None, None
        suffix_grids = grids[-runs:]
        if pixels is None:
            return suffix_grids, None
        per_image = [int(grid[0] * grid[1] * grid[2]) for grid in grids.tolist()]
        offset = sum(per_image[:-runs])
        return suffix_grids, pixels[offset:offset + sum(per_image[-runs:])]

    def _trim_tail(self, generated, end_id):
        """规整生成尾：去掉结尾的非 im_end eos（如 <|endoftext|>），确保以 <|im_end|> 收尾。"""
        eos = self._eos_ids()
        out = list(generated)
        while out and out[-1] in eos and out[-1] != end_id:
            out.pop()
        if not out or out[-1] != end_id:
            out.append(end_id)
        return out

    def _reuse_plan(self, prefix, inputs):
        """判断本轮能否续用会话前缀；能则返回拼接计划，否则返回 (None, 原因)。"""
        import torch
        marker, end_id = self._prefix_markers()
        ids = inputs['input_ids'][0].tolist()
        heads = self._marker_heads(ids, marker)
        if len(heads) < 2:
            return None, '本轮没有可拼接的上一轮助手段'
        head = heads[-2]
        if head != prefix['head']:
            return None, f'上一轮助手起点变化（旧 {prefix["head"]}，新 {head}）'
        rendered_prefix = prefix['rendered'][:head]
        if ids[:head] != rendered_prefix:
            mismatch = next((i for i, (a, b) in enumerate(zip(ids, rendered_prefix)) if a != b), head)
            return None, f'上下文不是严格追加（渲染序列首个差异位置 {mismatch}，旧长度 {head}，新长度 {len(ids)}）'
        try:
            end = ids.index(end_id, head + len(marker))
        except ValueError:
            return None, '上一轮助手回复没有结束标记'
        if end >= heads[-1]:
            return None, '上一轮助手结束标记越界，拼接点不可靠'
        suffix = ids[end + 1:]
        start = min(prefix['covered'], len(prefix['ids']))
        spliced = prefix['ids'] + suffix
        if len(spliced) <= start:
            return None, '没有需要新增的 token'
        mm = inputs.get('mm_token_type_ids')
        suffix_mm = mm[0, end + 1:].tolist() if mm is not None else [0] * len(suffix)
        spliced_mm = prefix['mm'] + suffix_mm
        runs = self._image_runs(suffix_mm)
        suffix_grids, suffix_pixels = self._suffix_images(inputs, runs)
        grids = inputs.get('image_grid_thw')
        prefix_grids = prefix['grids']
        if runs and grids is not None:
            tail_grids = grids[-runs:]
            spliced_grids = torch.cat([prefix_grids, tail_grids], dim=0) if prefix_grids is not None else tail_grids
        else:
            spliced_grids = prefix_grids
        prefix_pixels = prefix.get('pixels')
        if suffix_pixels is not None:
            spliced_pixels = torch.cat([prefix_pixels, suffix_pixels], dim=0) if prefix_pixels is not None else suffix_pixels
        else:
            spliced_pixels = prefix_pixels
        device = inputs['input_ids'].device
        spliced_ids = torch.tensor([spliced], device=device)
        spliced_mm_t = torch.tensor([spliced_mm], device=device, dtype=torch.long)
        position_ids = self._positions(spliced_ids, spliced_mm_t, spliced_grids)
        return {
            'ids': spliced, 'mm': spliced_mm, 'grids': spliced_grids, 'pixels': spliced_pixels,
            'head': head, 'start': start,
            'input_ids': spliced_ids[:, start:],
            'position_ids': position_ids[:, :, start:],
            'next_pos': int(position_ids[1:].max().item()) + 1,
            'pixel_values': suffix_pixels,
            'image_grid_thw': suffix_grids,
        }, None

    def _fed_inputs(self, plan, device):
        """把拼接后的整段 fed 序列还原成 generate 能直接吃的 inputs 字典（供整段重算对照）。"""
        import torch
        return {
            'input_ids': torch.tensor([plan['ids']], device=device),
            'mm_token_type_ids': torch.tensor([plan['mm']], device=device, dtype=torch.long),
            'pixel_values': plan['pixels'],
            'image_grid_thw': plan['grids'],
        }
