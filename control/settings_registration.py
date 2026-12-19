"""声明 engines 域设置并通过 Web 消息注册；字段来源仍是本域模型。"""
import asyncio
import types
from typing import Union
from dataclasses import fields as dataclass_fields
from typing import get_args, get_origin, get_type_hints

from domains.engines.config.ingest_config import IngestConfig
from domains.engines.schema import EngineSettings

def _type(annotation):
    origin = get_origin(annotation)
    if origin in (Union, types.UnionType):
        args = [arg for arg in get_args(annotation) if arg is not type(None)]
        value = args[0] if args else annotation
    else:
        value = annotation
    origin = get_origin(value) or value
    if origin is bool: return 'boolean'
    if origin is int: return 'integer'
    if origin is float: return 'number'
    if origin in (list, tuple): return 'string_list'
    if origin is dict: return 'json'
    return 'string'

def _model_fields(model):
    defaults = model().model_dump(mode='json')
    result = []
    for name, item in model.model_fields.items():
        ui = (item.json_schema_extra or {}).get('ui', {})
        field = {'name': name, 'label': ui.get('label') or name, 'type': _type(item.annotation)}
        if ui.get('help'): field['help'] = ui['help']
        if ui.get('secret'): field['secret'] = True
        if ui.get('hidden'): field['hidden'] = True
        options = ui.get('options')
        if isinstance(options, list): field['options'] = options
        if name in defaults: field['default'] = defaults[name]
        result.append(field)
    return result

_INGEST_LABELS = {
    'cookie_text': ('Cookie 内容', 'textarea', True, 'Netscape cookie 文本；密钥仅对引擎域返回'),
    'cookie_file': ('Cookie 文件路径', 'string', True, '留空时继续尝试其他 cookie 来源'),
    'cookies_from_browser': ('浏览器 Cookie 来源', 'string_list', False, '每行一个来源，例如 firefox'),
    'merge_format': ('合并输出格式', 'string', False, '留空使用 yt-dlp 默认格式'),
    'extractor_args': ('提取器参数', 'json', False, 'JSON 对象'),
    'js_runtime_node': ('Node 可执行文件路径', 'string', False, '必须是可执行文件'),
    'remote_components': ('远程组件', 'string_list', False, '每行一个组件名称'),
    'pot_base_url': ('POT 服务地址', 'url', False, 'bgutil POT 供给器地址'),
}
def _ingest_fields():
    annotations = get_type_hints(IngestConfig)
    result = []
    for item in dataclass_fields(IngestConfig):
        if item.name == 'cookie_refresher': continue
        label, widget, secret, help_text = _INGEST_LABELS[item.name]
        annotation = annotations[item.name]
        kind = _type(annotation)
        if widget == 'textarea': kind = 'textarea'
        elif widget == 'url': kind = 'url'
        field = {'name': item.name, 'label': label, 'type': kind, 'nullable': type(None) in get_args(annotation)}
        if help_text: field['help'] = help_text
        if secret: field['secret'] = True
        field['default'] = None
        result.append(field)
    return result

async def _legacy(sdk, category):
    rows = await sdk.storage_query(category=category, limit=2)
    if len(rows['items']) > 1: raise ValueError(category + ' 设置必须只有一条')
    return dict(rows['items'][0]['data']) if rows['items'] else {}

async def register_settings(sdk):
    initial = {
        'general': {**EngineSettings().model_dump(mode='json'), **(await _legacy(sdk, 'engines_settings'))},
        'ingest': await _legacy(sdk, 'engines_ingest_settings'),
    }
    sections = [
        {'id': 'general', 'label': EngineSettings.SECTION_LABEL, 'description': '模型权重目录、Hugging Face 与 Ollama 访问令牌、LLM 服务端点与模型选择。', 'fields': _model_fields(EngineSettings)},
        {'id': 'ingest', 'label': '视频采集', 'description': 'yt-dlp Cookie、格式与运行时配置。', 'fields': _ingest_fields()},
    ]
    for attempt in range(60):
        try:
            return (await sdk.request('web.settings_register', 'Durable', data={'sections': sections, 'initial_values': initial}, timeout=5))['data']
        except asyncio.CancelledError: raise
        except Exception as error:
            if attempt == 59: raise RuntimeError('无法向 Web 域注册 engines 设置') from error
            await asyncio.sleep(1)

