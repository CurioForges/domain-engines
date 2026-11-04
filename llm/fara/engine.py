"""Fara 1.5 native computer_use protocol, adapted to the existing GUI action contract."""
import json
import re
from pathlib import Path

from ..gui_runtime import Qwen35GuiEngine, frame_messages
from ..ui_tars.engine import read_screenshot

MODEL_ID = 'microsoft/Fara1.5-4B'
MODEL_REVISION = '776a33ae5b2ad503796a97ae20fdc66f61d2feea'
PROTOCOL = json.loads(Path(__file__).with_name('protocol.json').read_text(encoding='utf8'))


def system_prompt():
    tool = json.dumps({'type': 'function', 'function': PROTOCOL['tool']}, ensure_ascii=False)
    return (PROTOCOL['identity'] + '\n\n' + PROTOCOL['critical_points'] + '\n\n'
            + PROTOCOL['fn_call_format'].format(tool_descs=tool))


def parse_prediction(prediction):
    """Read the official XML-tagged JSON calls; keep native calls alongside normalized actions."""
    blocks = re.findall(r'<tool_call>\s*(.*?)\s*</tool_call>', prediction, flags=re.S)
    if not blocks:
        raise ValueError('Fara 未返回 computer_use 工具调用：' + prediction)
    calls, actions = [], []
    thought = prediction.split('<tool_call>', 1)[0].strip()
    allowed = PROTOCOL['tool']['parameters']['properties']['action']['enum']
    for block in blocks:
        call = json.loads(block)
        if call.get('name') != 'computer_use' or not isinstance(call.get('arguments'), dict):
            raise ValueError('Fara 工具调用不符合 computer_use 契约')
        args = call['arguments']; kind = args.get('action')
        if kind not in allowed:
            raise ValueError('Fara 未知原生动作：' + str(kind))
        inputs = {}
        if 'coordinate' in args:
            x, y = args['coordinate']
            inputs['start_box'] = json.dumps([x / 1000, y / 1000, x / 1000, y / 1000])
        if kind in ('left_click', 'right_click', 'double_click', 'triple_click'):
            inputs.update(count={'double_click': 2, 'triple_click': 3}.get(kind, 1),
                          button='right' if kind == 'right_click' else 'left')
            normalized = 'click'
        elif kind == 'type':
            normalized = 'type'; inputs['content'] = args['text']
        elif kind == 'key':
            normalized = 'hotkey'; inputs['key'] = ' '.join(args['keys'])
        elif kind in ('scroll', 'hscroll'):
            normalized = 'wheel'
            inputs.update(dx=-args['pixels'] / 1000 if kind == 'hscroll' else 0,
                          dy=-args['pixels'] / 1000 if kind == 'scroll' else 0)
        elif kind == 'wait':
            normalized = 'wait'; inputs['ms'] = args['time'] * 1000
        elif kind == 'terminate':
            normalized = 'finished'; inputs['content'] = args['answer']
        else:
            normalized = kind
            inputs.update(args)
        calls.append(call)
        actions.append({'action_type': normalized, 'action_inputs': inputs,
                        'thought': thought, 'text': prediction})
    return calls, actions


def messages_for(instruction, current, history, system=None):
    # Fara 的系统提示词是固定协议，不接受调用方注入；system 参数仅为统一签名。
    return frame_messages(instruction, current, history, system_prompt(), read_screenshot,
                          lambda text: '<tool_response>\n' + text + '\n</tool_response>')


class FaraEngine(Qwen35GuiEngine):
    """Fara1.5-4B 原生视觉操作模型。instruction、screenshot/screenshot_base64、完整history；返回原始prediction、nativeToolCalls、统一parsedPredictions及screenContext。"""
    ENV = 'fara'
    HEAVY_INFERENCE = True
    MODEL_PARALLEL = True
    VRAM_GB = 12.0
    MODEL_ID = MODEL_ID
    MODEL_REVISION = MODEL_REVISION
    PROTOCOL = 'fara1.5'

    def _messages_for(self, instruction, current, history, system=None):
        return messages_for(instruction, current, history, system=system)

    def _parse_prediction(self, prediction):
        return parse_prediction(prediction)
