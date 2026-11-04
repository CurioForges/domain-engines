"""Draft probe input contract, independent of stored settings and model dependencies."""
def validate_probe(data):
    allowed = {'host', 'token', 'model', 'capability', 'mode'}
    if not isinstance(data, dict) or set(data) - allowed:
        raise ValueError('探测仅接受 host、token、model、capability、mode')
    result = {'token': '', 'capability': 'chat', 'mode': 'inference', **data}
    for name in ('host', 'token', 'model', 'capability', 'mode'):
        value = result.get(name)
        if not isinstance(value, str) or any(c in value for c in ('\0', '\n', '\r')):
            raise ValueError(f'探测参数 {name} 必须是单行文本')
        result[name] = value.strip()
    if not result['host'] or not result['model']:
        raise ValueError('探测必须提供 host 与 model')
    if result['capability'] not in ('chat', 'embedding'):
        raise ValueError('capability 必须是 chat 或 embedding')
    if result['mode'] not in ('inference', 'models'):
        raise ValueError('mode 必须是 inference 或 models')
    return result
