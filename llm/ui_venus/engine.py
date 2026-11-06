"""UI-Venus-2 native browser actions adapted to the existing screenshot contract."""
import json

from ..gui_runtime import Qwen35GuiEngine, frame_messages
from ..ui_tars.engine import read_screenshot
from .protocol import compose_system, parse_action

MODEL_ID = 'inclusionAI/UI-Venus-2-9B'
MODEL_REVISION = '90d6dfe13ece735f82793635b69bcc10c710e2ab'


def system_prompt(system=None, instruction=None):
    """system 是调用方注入的稳定任务；未注入时沿用 instruction（旧行为）。"""
    return compose_system(system if system is not None else (instruction or ''))


def messages_for(instruction, current, history, system=None):
    return frame_messages(instruction, current, history, system_prompt(system, instruction), read_screenshot)


def parse_prediction(prediction):
    reasoning = prediction.split('</think>', 1)[0].removeprefix('<think>').strip() if '</think>' in prediction else ''
    name, args, thought = parse_action(prediction, reasoning)
    inputs = {}

    def box(value):
        x, y = value
        return json.dumps([float(x) / 1000, float(y) / 1000] * 2)

    if 'point' in args:
        inputs['start_box'] = box(args['point'])
    if name in ('click', 'doubleclick'):
        kind = 'click'
        inputs['count'] = 2 if name == 'doubleclick' else 1
    elif name == 'hover':
        kind = 'mouse_move'
    elif name == 'drag':
        kind = 'drag'
        inputs.update(start_box=box(args['start']), end_box=box(args['end']))
    elif name == 'scroll':
        kind = 'wheel'
        deltas = {'up': (0, -2 / 3), 'down': (0, 2 / 3),
                  'left': (-2 / 3, 0), 'right': (2 / 3, 0)}
        dx, dy = deltas[args.get('direction', 'down').lower()]
        inputs.update(dx=dx, dy=dy)
    elif name == 'type':
        kind = 'type'; inputs['content'] = args.get('content', '')
    elif name == 'hotkey':
        kind = 'hotkey'
        keys = args.get('keys', ())
        inputs['key'] = ' '.join((keys,) if isinstance(keys, str) else keys)
    elif name in ('pressenter', 'presshome'):
        kind = 'hotkey'; inputs['key'] = 'Enter' if name == 'pressenter' else 'Home'
    elif name == 'pressback':
        kind = 'history_back'
    elif name == 'launch':
        kind = 'visit_url'; inputs['url'] = args['url']
    elif name == 'wait':
        kind = 'wait'; inputs['ms'] = 3000
    elif name == 'takenote':
        kind = 'pause_and_memorize_fact'; inputs['fact'] = args.get('content', '')
    elif name == 'calluser':
        kind = 'ask_user_question'; inputs['question'] = args.get('content', '')
    elif name == 'finished':
        kind = 'finished'; inputs['content'] = args.get('content', '')
    elif name == 'geturl':
        kind = 'get_url'
    elif name == 'longpress':
        kind = 'long_press'; inputs['duration'] = args.get('duration', 20)
    elif name == 'selectoption':
        kind = 'select_option'; inputs['index'] = int(args['index'])
    elif name == 'upload':
        kind = 'upload'; inputs['file'] = str(args.get('file', ''))
    else:
        raise ValueError('UI-Venus 未接入的原生浏览器动作：' + name)
    return [{'name': name, 'arguments': args}], [{'action_type': kind,
        'action_inputs': inputs, 'thought': thought, 'text': prediction}]


class UIVenusEngine(Qwen35GuiEngine):
    """UI-Venus-2-9B 原生浏览器模型。instruction、screenshot/screenshot_base64、完整history；返回原始prediction、nativeToolCalls、统一parsedPredictions和screenContext。"""
    ENV = 'ui-venus'
    HEAVY_INFERENCE = True
    MODEL_PARALLEL = True
    VRAM_GB = 22.0
    MODEL_ID = MODEL_ID
    MODEL_REVISION = MODEL_REVISION
    PROTOCOL = 'ui-venus-2-browser'

    def _load_impl(self, device_id=None):
        from .linear_prefill import register
        register()
        super()._load_impl(device_id)

    def _messages_for(self, instruction, current, history, system=None):
        return messages_for(instruction, current, history, system=system)

    def _parse_prediction(self, prediction):
        return parse_prediction(prediction)
