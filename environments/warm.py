"""引擎环境暖机:后台先把重 import 跑一遍,把首次载入的冷成本从第一个任务上挪走。

为什么需要:同一个引擎、同一个环境,冷载入 183 s、热载入 11.9 s(2026-11-12 实测,
OverlapDetectEngine)。差异几乎全在 `import torch + pyannote.audio` 这一段——冷的时候
131 s,热的时候 8~10 s:首批 DLL 的系统页缓存 + 杀软实时扫描都算在这段里,而它发生在
worker 进程内、任务已经开始等待之后。暖机就是替第一个任务先把这笔钱付掉。

约束:
  · 只读、不占 GPU、不加载权重、不联网;
  · 只暖**已构建好**的环境,缺环境直接跳过(建环境是 prewarm 的职责,不在暖机里做);
  · 尽力而为:单个模块失败只记一行,不算整体失败。
"""
from __future__ import annotations

import json
import os
import subprocess
import tempfile
import time

# 每个环境按真实载入路径里最贵的模块取(不是装了什么就 import 什么)。
WARM_IMPORTS = {
    'speech': ('torch', 'pyannote.audio'),
    'hf4-media': ('torch', 'transformers'),
    'hf5-media': ('torch', 'transformers'),
    'indextts': ('torch',),
    'fara': ('torch', 'transformers'),
    'paddle-ocr': ('torch',),
    'flux-nunchaku': ('torch',),
    'ui-venus': ('torch',),
}

# 顺序即价值排序:speech 的重载入最贵(183 s),其次是 transformers 系。
WARM_ORDER = ('speech', 'hf4-media', 'hf5-media', 'indextts', 'fara', 'paddle-ocr', 'flux-nunchaku', 'ui-venus')

# 暖机脚本在**目标环境自己的解释器**里跑,只依赖标准库;结果写 JSON 回读,
# 避免为了拿一行输出就去管道通信(Windows 下容易和取消逻辑打架)。
_SCRIPT = r'''
import importlib, json, sys, time
out = sys.argv[1]
result = {}
for name in sys.argv[2:]:
    started = time.time()
    try:
        importlib.import_module(name)
    except BaseException as exc:
        text = str(exc).strip().splitlines()
        reason = (type(exc).__name__ + ': ' + text[0][:200]) if text else type(exc).__name__
        result[name] = 'FAIL ' + reason
    else:
        result[name] = round(time.time() - started, 2)
json.dump(result, open(out, 'w', encoding='utf-8'))
'''


def disabled() -> bool:
    """环境变量开关:ATELIER_ENGINE_WARM=off/0/false 时不暖机(排查/低配机用)。"""
    return str(os.environ.get('ATELIER_ENGINE_WARM', '')).strip().lower() in ('0', 'off', 'false', 'no')


def warm_profile(profile: str, *, cancelled=lambda: False, timeout: float = 900.0) -> dict:
    """在一个独立进程里 import 该环境的暖机模块,返回耗时明细。

    环境不存在/未构建 → {'status': 'unavailable'}；被取消 → {'status': 'cancelled'}。
    单模块失败不算整体失败,明细放在 modules 里。
    """
    from .profiles import python_for

    modules = WARM_IMPORTS.get(profile, ())
    if not modules:
        return {'status': 'unavailable', 'reason': '没有暖机清单'}
    try:
        python = python_for(profile)
    except Exception as error:  # noqa: BLE001  未构建/未发布/注册表不一致都算"现在不暖"
        return {'status': 'unavailable', 'reason': str(error)}

    handle, out_path = tempfile.mkstemp(prefix=f'atelier-warm-{profile}-', suffix='.json')
    os.close(handle)
    started = time.perf_counter()
    try:
        env = os.environ.copy()
        env.setdefault('PYTHONIOENCODING', 'utf-8')
        # 低于普通优先级：暖机只该吃空闲 CPU，不能和真正的任务抢。
        flags = getattr(subprocess, 'BELOW_NORMAL_PRIORITY_CLASS', 0) if os.name == 'nt' else 0
        proc = subprocess.Popen(
            [str(python), '-c', _SCRIPT, out_path, *modules],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, env=env, creationflags=flags)
        try:
            while True:
                if cancelled():
                    proc.kill()
                    proc.wait(timeout=30)
                    return {'status': 'cancelled', 'elapsed': time.perf_counter() - started}
                if proc.poll() is not None:
                    break
                if time.perf_counter() - started > timeout:
                    proc.kill()
                    proc.wait(timeout=30)
                    return {'status': 'timeout', 'elapsed': time.perf_counter() - started}
                time.sleep(0.2)
        finally:
            if proc.poll() is None:
                proc.kill()
        elapsed = time.perf_counter() - started
        try:
            with open(out_path, encoding='utf-8') as stream:
                detail = json.load(stream)
        except Exception:  # noqa: BLE001  子进程崩了(缺 DLL、CUDA 初始化失败)就没有结果文件
            detail = {}
        status = 'ready' if detail else 'failed'
        return {'status': status, 'elapsed': elapsed, 'modules': detail, 'returncode': proc.returncode}
    finally:
        try:
            os.unlink(out_path)
        except OSError:
            pass


def describe(result: dict) -> str:
    """一行摘要:'torch 2.1, pyannote.audio 9.9' / 'torch FAIL ImportError: …'。"""
    detail = result.get('modules') or {}
    parts = []
    for name, value in detail.items():
        parts.append(f'{name} {value}' if isinstance(value, (int, float)) else f'{name} {value}')
    return ', '.join(parts) or (result.get('reason') or result.get('status') or '')
