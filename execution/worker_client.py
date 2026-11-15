"""Private engine-domain JSON transport. Uses only the Python standard library.

Every child starts with its own interpreter and a separate process group. This
transport never imports an engine or deserializes model objects in the controller.
"""
from __future__ import annotations
import json
import base64
import os
import select
import signal
import socket
import subprocess
import threading
import queue
import time
from domains.engines.environments.profiles import CODE_ROOT, PROJECT_ROOT, RUNTIME_ROOT, ensure_python, tool_paths_for
from domains.engines.config.runtime_settings import worker_environment


class WorkerCancelled(RuntimeError):
    pass


class WorkerSession:
    def __init__(self, profile, *, cpu_only=False, cancelled=lambda: False, on_event=None,
                 runtime_settings=None, call_id=None):
        self.call_id = call_id   # 每条请求都带上,worker 侧据此统一日志 phase/进度 key 的 id
        self.cancelled = cancelled
        self.on_event = on_event or (lambda event: None)
        self._buffer = b''
        self._closed = False
        self._pending = False
        self._finished = False
        self._release_ack = False
        self._job = None
        self._owns_group = os.environ.get('ATELIER_ENGINE_WORKER_ACTIVE') != '1'
        runtime_environment = worker_environment(
            {} if runtime_settings is None else runtime_settings, os.environ, RUNTIME_ROOT)
        self.profile = profile
        self._stage('preparing_environment')
        python = ensure_python(profile, cancelled=cancelled,
            emit=lambda message: self.on_event({'event': 'log', 'record': {
                'level': 'INFO', 'layer': 'ENGINES', 'component': profile,
                'message': message}}))
        self._channel, child = socket.socketpair()
        environment = {k: v for k, v in os.environ.items()
                       if not k.startswith('ATELIER_IPC_') and k not in ('PYTHONHOME', 'PYTHONPATH')}
        environment.update(ATELIER_ENGINE_PROFILE=profile, ATELIER_ENGINE_WORKER_ACTIVE='1')
        # Worker 执行 engine-code 里的 sourceless .pyc，不读取发布包中的源码目录。
        engine_code = str(CODE_ROOT)
        if engine_code:
            inherited = os.environ.get('PYTHONPATH', '')
            environment['PYTHONPATH'] = os.pathsep.join(
                part for part in (engine_code, inherited) if part)
        environment.update(runtime_environment)
        tool_paths = tool_paths_for(profile)
        if tool_paths:
            environment['PATH'] = os.pathsep.join(tool_paths + [environment.get('PATH', '')])
        environment.setdefault('PLAYWRIGHT_BROWSERS_PATH', str(PROJECT_ROOT / 'engine-browser-assets'))
        if cpu_only:
            environment['CUDA_VISIBLE_DEVICES'] = ''
        try:
            self._stage('starting_worker')
            command = [str(python), '-m', 'domains.engines.execution.worker']
            if os.name == 'nt':
                # Windows sockets must be duplicated for the child's actual PID;
                # inheriting a POSIX descriptor number is not supported.
                environment['ATELIER_ENGINE_WORKER_SOCKET_STDIN'] = '1'
                self.process = subprocess.Popen(command, cwd=RUNTIME_ROOT, env=environment,
                    stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
                from .windows_job import WindowsJob
                bootstrap = queue.Queue(maxsize=1)
                reader = threading.Thread(target=lambda: bootstrap.put(self.process.stdout.readline()), daemon=True)
                reader.start()
                while True:
                    if cancelled():
                        raise WorkerCancelled('执行进程启动已取消')
                    try:
                        raw = bootstrap.get(timeout=0.2)
                        break
                    except queue.Empty:
                        if self.process.poll() is not None:
                            try:
                                raw = bootstrap.get(timeout=0.5)   # 排空退出前的最后一行
                                break
                            except queue.Empty:
                                raise RuntimeError(
                                    f'Windows 执行进程在启动握手前退出，退出码={self.process.returncode}')
                reader.join()
                if not raw:
                    raise RuntimeError('Windows 执行进程启动握手无输出')
                hello = json.loads(raw)
                if hello.get('event') != 'worker_bootstrap' or type(hello.get('pid')) is not int:
                    raise RuntimeError('Windows 执行进程启动握手无效')
                self.worker_pid = hello['pid']
                # Bind the actual interpreter, before it receives its socket or
                # starts model work. Venv redirectors can own their own nested job.
                self._job = WindowsJob(self.worker_pid)
                self.process.stdin.write(base64.b64encode(child.share(self.worker_pid)) + b'\n')
                self.process.stdin.close()
            else:
                environment['ATELIER_ENGINE_WORKER_FD'] = str(child.fileno())
                self.process = subprocess.Popen(command, cwd=RUNTIME_ROOT, env=environment,
                    pass_fds=(child.fileno(),), start_new_session=self._owns_group,
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
                self.worker_pid = self.process.pid
        except BaseException:
            self._channel.close()
            if self._job is not None:
                self._job.close()
            process = getattr(self, 'process', None)
            if process is not None:
                if process.stdin is not None:
                    process.stdin.close()
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
                for stream in (process.stdout, process.stderr):
                    if stream is not None:
                        stream.close()
            raise
        finally:
            child.close()
        self._pumps = []
        for stream, level in ((self.process.stdout, 'INFO'), (self.process.stderr, 'WARNING')):
            pump = threading.Thread(target=self._diagnostics, args=(stream, level), daemon=True)
            pump.start()
            self._pumps.append(pump)
        try:
            self._stage('worker_ready')
        except BaseException:
            self.close()
            raise

    def _stage(self, stage, **details):
        self.on_event({'event': 'stage', 'stage': stage, 'stage_at': time.time(),
                       'worker_pid': getattr(self, 'worker_pid', None), 'profile': self.profile, **details})

    def _exit_code(self):
        return self._job.exit_code() if os.name == 'nt' and self._job is not None else self.process.poll()

    def _assert_running(self):
        code = self._exit_code()
        if code is not None:
            raise RuntimeError(f'Worker 在执行收口前退出，退出码={code}')

    def _diagnostics(self, stream, level):
        # 惰性导入:本模块的契约是"只用标准库、不在控制器里加载引擎",不要在模块顶层拉 base 包。
        from domains.engines.base.kernel_logging import collapse_progress
        try:
            for line in iter(stream.readline, b''):
                text = line.decode('utf-8', errors='replace').rstrip()
                if not text:
                    continue
                # 这里的每一行都是 worker 的原始 stdout/stderr:第三方库（modelscope 的 tqdm）
                # 会把下载进度刷在上面,一次 3G 权重上万行,直接把运行日志和历史冲掉。
                # 进度行不进"运行日志",而是折成内核的进度日志（ephemeral + key + frac）:
                # 前端只有一行原地刷新,重复重绘返回 None 时直接丢弃、不产生任何记录。
                record = collapse_progress({'level': level, 'layer': 'ENGINES',
                                            'component': 'Worker', 'message': text, 'phase': ''})
                if record is None:
                    continue
                self.on_event({'event': 'log', 'record': record})
        finally:
            stream.close()

    def request(self, command, *, call_id=None, **payload):
        if self._closed:
            raise RuntimeError('执行进程已关闭')
        if self.cancelled():
            raise WorkerCancelled('引擎调用已取消')
        if self._pending:
            raise RuntimeError('上一个工作请求尚未收口')
        self._assert_running()
        self._stage({'open': 'loading', 'infer': 'inferring', 'tool': 'executing_tool',
                     'map_concurrent': 'executing_batch', 'close': 'releasing'}.get(command, 'executing'), operation=command)
        self._pending = True
        effective_call_id = call_id or self.call_id
        self._channel.sendall(json.dumps({'op': command, **({'call_id': effective_call_id} if effective_call_id else {}), **payload},
                                         ensure_ascii=False, allow_nan=False).encode() + b'\n')
        while True:
            if self.cancelled():
                raise WorkerCancelled('引擎调用已取消')
            if b'\n' not in self._buffer:
                if not select.select([self._channel], [], [], 0.2)[0]:
                    self._assert_running()
                    continue
                chunk = self._channel.recv(65536)
                if not chunk:
                    raise RuntimeError(f'引擎执行进程断开，退出码={self._exit_code()}')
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
                if command == 'close':
                    self._release_ack = True
                self._stage('worker_ready' if command != 'close' else 'release_confirmed', operation=command)
                return event['data']
            self.on_event(event)

    def close(self):
        if self._closed:
            return
        self._closed = True
        self._channel.close()
        process = self.process
        # Reap descendants even after the original worker has exited.
        if os.name == 'nt' and self._job is not None:
            self._job.close()
        try:
            if os.name != 'nt' and self._owns_group:
                os.killpg(process.pid, signal.SIGTERM)
            elif process.poll() is None:
                process.terminate()
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            if os.name != 'nt' and self._owns_group:
                os.killpg(process.pid, signal.SIGKILL)
            elif process.poll() is None:
                process.kill()
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
        for pump in self._pumps:
            pump.join(timeout=3)

    def finish(self):
        if self._finished:
            return
        try:
            if self.cancelled():
                raise WorkerCancelled('引擎调用已取消')
            if self._closed or self._pending:
                raise RuntimeError('Worker 未完成执行和释放确认')
            if not self._release_ack:
                self._assert_running()
                self.request('close')
            if os.name == 'nt' and self._job is not None:
                code = self._job.wait_exit(30)
                self.process.wait(timeout=30)
            else:
                code = self.process.wait(timeout=30)
            if code != 0:
                raise RuntimeError(f'工作进程释放后异常退出: {code}')
            self._finished = True
            self._stage('released')
        finally:
            self.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            self.finish()
        else:
            self.close()

