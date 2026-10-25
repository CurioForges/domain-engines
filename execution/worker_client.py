"""Private engine-domain JSON transport. Uses only the Python standard library.

Every child starts with its own interpreter and a separate process group. This
transport never imports an engine or deserializes model objects in the controller.
"""
from __future__ import annotations
import json
import os
import select
import signal
import socket
import subprocess
import threading
from domains.engines.environments.profiles import ROOT, python_for


class WorkerCancelled(RuntimeError):
    pass


class WorkerSession:
    def __init__(self, profile, *, cpu_only=False, cancelled=lambda: False, on_event=None):
        self.cancelled = cancelled
        self.on_event = on_event or (lambda event: None)
        self._buffer = b''
        self._closed = False
        self._pending = False
        self._owns_group = os.environ.get('ATELIER_ENGINE_WORKER_ACTIVE') != '1'
        self._channel, child = socket.socketpair()
        environment = {k: v for k, v in os.environ.items()
                       if not k.startswith('ATELIER_IPC_') and k not in ('PYTHONHOME', 'PYTHONPATH')}
        environment.update(ATELIER_ENGINE_PROFILE=profile, ATELIER_ENGINE_WORKER_FD=str(child.fileno()),
                           ATELIER_ENGINE_WORKER_ACTIVE='1')
        environment.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(ROOT / 'data/engine-browser-assets'))
        if cpu_only:
            environment['CUDA_VISIBLE_DEVICES'] = ''
        try:
            self.process = subprocess.Popen([str(python_for(profile)), '-m', 'domains.engines.execution.worker'],
                cwd=ROOT, env=environment, pass_fds=(child.fileno(),), start_new_session=self._owns_group,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except BaseException:
            self._channel.close()
            raise
        finally:
            child.close()
        self._pumps = []
        for stream, level in ((self.process.stdout, 'INFO'), (self.process.stderr, 'WARNING')):
            pump = threading.Thread(target=self._diagnostics, args=(stream, level), daemon=True)
            pump.start()
            self._pumps.append(pump)

    def _diagnostics(self, stream, level):
        try:
            for line in iter(stream.readline, b''):
                text = line.decode('utf-8', errors='replace').rstrip()
                if text:
                    self.on_event({'event': 'log', 'record': {'level': level, 'layer': 'ENGINES',
                        'component': 'Worker', 'message': text, 'phase': ''}})
        finally:
            stream.close()

    def request(self, command, **payload):
        if self._closed:
            raise RuntimeError('执行进程已关闭')
        if self.cancelled():
            raise WorkerCancelled('引擎调用已取消')
        if self._pending:
            raise RuntimeError('上一个工作请求尚未收口')
        self._pending = True
        self._channel.sendall(json.dumps({'op': command, **payload}, ensure_ascii=False,
                                         allow_nan=False).encode() + b'\n')
        while True:
            if self.cancelled():
                raise WorkerCancelled('引擎调用已取消')
            if b'\n' not in self._buffer:
                if not select.select([self._channel], [], [], 0.2)[0]:
                    continue
                chunk = self._channel.recv(65536)
                if not chunk:
                    raise RuntimeError(f'引擎执行进程断开，退出码={self.process.poll()}')
                self._buffer += chunk
                if len(self._buffer) > 64 * 1024 * 1024:
                    raise ValueError('执行进程 JSON 帧超过 64 MiB，产物必须用文件引用')
                continue
            line, self._buffer = self._buffer.split(b'\n', 1)
            event = json.loads(line)
            if event['event'] == 'result':
                self._pending = False
                if not event['ok']:
                    raise RuntimeError(event['error'] + '\n' + event.get('traceback', ''))
                return event['data']
            self.on_event(event)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._channel.close()
        process = self.process
        # Signal the group even if its original leader exited: its workers may remain.
        try:
            os.killpg(process.pid, signal.SIGTERM) if self._owns_group else process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(process.pid, signal.SIGKILL) if self._owns_group else process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
        for pump in self._pumps:
            pump.join(timeout=3)

    def finish(self):
        try:
            if not self._closed and not self._pending and not self.cancelled() and self.process.poll() is None:
                self.request('close')
                code = self.process.wait(timeout=30)
                if code != 0:
                    raise RuntimeError(f'工作进程释放后异常退出: {code}')
        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish()
        else:
            try:
                self.finish()
            except Exception:
                self.close()

