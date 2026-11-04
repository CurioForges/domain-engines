"""Clean execution entrypoint. Only this process imports model and media libraries."""
from __future__ import annotations
import asyncio
import base64
import contextlib
import json
import logging
import os
from pathlib import Path
import signal
import sys
import socket
import threading
import traceback

from domains.engines.execution.worker_context import SETTINGS


def main():
    if os.name == 'nt':
        if os.environ.pop('ATELIER_ENGINE_WORKER_SOCKET_STDIN', None) != '1':
            raise RuntimeError('缺少 Windows 执行进程 socket 引导')
        # A Windows venv redirector can have a different PID from Python itself.
        print(json.dumps({'event': 'worker_bootstrap', 'pid': os.getpid()}), flush=True)
        channel = socket.fromshare(base64.b64decode(sys.stdin.buffer.readline()))
        sys.stdin.close()
    else:
        channel = socket.socket(fileno=int(os.environ.pop('ATELIER_ENGINE_WORKER_FD')))
    channel.set_inheritable(False)
    stream = channel.makefile('rb')
    send_lock = threading.Lock()
    def send(value):
        raw = json.dumps(value, ensure_ascii=False, allow_nan=False).encode() + b'\n'
        with send_lock:
            channel.sendall(raw)

    from domains.engines.execution import worker_context
    worker_context.EVENT_SINK = send

    from domains.engines.config.runtime_settings import initialize_model_libraries
    initialize_model_libraries()
    from atelier_runtime import logger
    logger.detach_console()
    class Relay(logging.Handler):
        def emit(self, record):
            if getattr(record, 'console_only', False):
                return
            send({'event': 'log', 'record': {'ts': record.created, 'level': record.levelname,
                'layer': getattr(record, 'layer', '') or 'ENGINES',
                'component': getattr(record, 'component', '') or '',
                'phase': getattr(record, 'phase', '') or '', 'message': record.getMessage()}})
    relay = Relay()
    logging.getLogger(logger.ROOT).addHandler(relay)
    logging.getLogger(logger.ROOT).setLevel(logging.INFO)
    progress_stop = threading.Event()
    progress_ready = threading.Event()
    def forward_progress():
        async def run():
            queue = logger.subscribe()
            progress_ready.set()
            try:
                while not progress_stop.is_set():
                    try:
                        record = await asyncio.wait_for(queue.get(), timeout=0.1)
                    except asyncio.TimeoutError:
                        continue
                    if record.get('ephemeral'):
                        send({'event': 'log', 'record': record})
            finally:
                logger.unsubscribe(queue)
        asyncio.run(run())
    progress_thread = threading.Thread(target=forward_progress, daemon=True)
    progress_thread.start()
    progress_ready.wait()
    def stop(*_):
        raise KeyboardInterrupt('执行进程收到取消/停止')
    signal.signal(signal.SIGTERM, stop)

    from domains.engines.base import cancellation_scope, heavy_inference_scope
    from domains.engines.control.catalog import discover
    from domains.engines.execution.message_data import EngineData
    catalog = discover()
    codec = EngineData(Path.cwd() / 'data/engine-artifacts', Path.cwd() / 'data/pipelines-artifacts')
    engine = None

    def progress(done, total):
        send({'event': 'progress', 'done': done, 'total': total})

    def resolve(name):
        declaration = catalog[name]
        if declaration.env != os.environ['ATELIER_ENGINE_PROFILE']:
            raise ValueError(f'{name} 需要 {declaration.env}，不能在当前环境执行')
        return declaration.load()

    def prepare(settings):
        SETTINGS.clear()
        SETTINGS.update(settings)
        if settings:
            from domains.engines.config.llm_config import prime_engine_config
            prime_engine_config(settings)

    try:
        for raw in stream:
            request = json.loads(raw)
            operation = request.pop('op')
            closing = operation == 'close'
            try:
                from domains.engines.execution.call_context import set_current
                set_current(request.get('call_id'))
                with heavy_inference_scope(), cancellation_scope(lambda: False, RuntimeError):
                    if operation == 'identity':
                        from domains.engines.base.weights import models_dir
                        from huggingface_hub import constants as hub_constants
                        result = {'pid': os.getpid(), 'profile': os.environ['ATELIER_ENGINE_PROFILE'],
                                  'python_prefix': sys.prefix, 'python_executable': sys.executable,
                                  'models_dir': str(models_dir().resolve()),
                                  'huggingface_hub_cache': hub_constants.HF_HUB_CACHE,
                                  'huggingface_home': hub_constants.HF_HOME,
                                  'modelscope_credential_dir': str(sys.modules['modelscope.hub.api'].ModelScopeConfig.path_credential)
                                      if 'modelscope.hub.api' in sys.modules else None,
                                  'huggingface_token_configured': bool(os.environ.get('HF_TOKEN')),
                                  'huggingface_token_aliases_match': os.environ.get('HF_TOKEN', '') == os.environ.get('HUGGINGFACE_TOKEN', '')}
                    elif operation == 'open':
                        if engine is not None:
                            raise RuntimeError('执行进程已有引擎')
                        prepare(request.get('settings', {}))
                        cls = resolve(request['engine'])
                        # Input authority is selected by the parent from the message sender.
                        codec.input_root = Path(request.get('input_root') or codec.root).resolve()
                        engine = cls(**codec.decode(request.get('init', {})))
                        engine._in_worker = True
                        engine.__enter__()
                        result = {'loaded': True, 'engine': cls.__name__, 'pid': os.getpid(),
                                  'profile': cls.ENV, 'device': engine.device,
                                  'python_prefix': sys.prefix, 'python_executable': sys.executable,
                                  'model_source': engine._model_source}
                    elif operation == 'infer':
                        if engine is None:
                            raise RuntimeError('执行进程尚未加载引擎')
                        result = codec.encode(engine.infer(*codec.decode(request.get('args', [])),
                                                          **codec.decode(request.get('kwargs', {}))))
                    elif operation == 'map_concurrent':
                        prepare(request.get('settings', {}))
                        cls = resolve(request['engine'])
                        codec.input_root = Path(request.get('input_root') or codec.root).resolve()
                        from domains.engines.execution.batch_results import call_inference, collect_inference
                        result = codec.encode(cls.map_concurrent(codec.decode(request['items']),
                            work=collect_inference if request.get('collect_errors') else call_inference,
                            on_progress=progress, max_cards=request.get('max_cards'),
                            auto_width=bool(request.get('auto_width')),
                            **codec.decode(request.get('init', {}))))
                    elif operation == 'tool':
                        import importlib
                        modules = {'audio_ops', 'image_ops', 'video_ops', 'llm_ops', 'worker_tools', 'source_probe'}
                        module = request['module']
                        if module not in modules or request['operation'].startswith('_'):
                            raise ValueError('未知执行工具')
                        codec.input_root = Path(request.get('input_root') or codec.root).resolve()
                        function = getattr(importlib.import_module('domains.engines.tools.' + module), request['operation'])
                        result = codec.encode(function(**codec.decode(request.get('kwargs', {}))))
                    elif closing:
                        if engine is not None:
                            engine.release()
                            engine = None
                        result = {'released': True}
                    else:
                        raise ValueError('未知执行命令')
                    send({'event': 'result', 'ok': True, 'data': result})
            except Exception as error:
                send({'event': 'result', 'ok': False, 'error': str(error), 'traceback': traceback.format_exc()})
            if closing:
                break
    finally:
        if engine is not None:
            engine.release()
        progress_stop.set()
        progress_thread.join(timeout=1)
        logging.getLogger(logger.ROOT).removeHandler(relay)
        stream.close()
        channel.close()
        worker_context.EVENT_SINK = None


if __name__ == '__main__':
    main()
