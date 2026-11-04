"""批量项的调用适配：item 可为 {args?, kwargs?}、纯 kwargs 字典或单个位置参数。

引擎域批量入口统一传 ``{args, kwargs}``；直接调用 ``map_concurrent(items, work=None)``
的旧路径仍走 ``_mp_default_work``，不受影响。
"""


def call_inference(engine, item):
    """执行一项；异常向上抛（失败即中止整批）。"""
    if not isinstance(item, dict):
        return engine.infer(item)
    if 'args' in item or 'kwargs' in item:
        return engine.infer(*(item.get('args') or []), **(item.get('kwargs') or {}))
    return engine.infer(**item)


def collect_inference(engine, item):
    """执行一项并把成功/失败折进结果，供 collect_errors 批次使用。"""
    try:
        return {'ok': True, 'data': call_inference(engine, item)}
    except Exception as exc:  # noqa: BLE001
        return {'ok': False, 'error': str(exc)}
