"""Build complete engine profiles into versioned, atomically published environments."""
from __future__ import annotations
import argparse
from collections import deque
from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import threading
import time

from domains.engines.environments.profiles import (
    EXECUTION_PROFILES, ROOT, PROJECT_ROOT, environment_python, python_for, project_for,
)

HERE = Path(__file__).resolve().parent
VENVS = ROOT / '.venvs'
REGISTRY = VENVS / 'engine-environments.json'
PYTHON_INSTALLS = VENVS / '.python'


def discover_envs():
    # Discovery reads declarations, never imports a model or inference library.
    from domains.engines.control.catalog import discover
    found = {profile: [] for profile in EXECUTION_PROFILES}
    for declaration in discover().values():
        found[declaration.env].append(declaration.name)
    return found


def _check_cancelled(cancelled):
    if cancelled():
        raise RuntimeError('引擎环境构建已取消；未发布未完成环境')


@contextmanager
def _build_lock(cancelled):
    """Serialize CLI and automatic publication across processes on both platforms."""
    with (VENVS / '.engine-build.lock').open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            if lock.seek(0, 2) == 0:
                lock.write(b'\0')
                lock.flush()
            def acquire():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            def release():
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            def acquire():
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            def release():
                fcntl.flock(lock, fcntl.LOCK_UN)
        while True:
            _check_cancelled(cancelled)
            try:
                acquire()
                break
            except (BlockingIOError, PermissionError):
                threading.Event().wait(0.2)
        try:
            yield
        finally:
            release()


def _stop(process):
    if os.name == 'nt':
        subprocess.run([str(Path(os.environ['SystemRoot']) / 'System32/taskkill.exe'),
                        '/PID', str(process.pid), '/T', '/F'],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    else:
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        if os.name == 'nt':
            process.kill()
        else:
            os.killpg(process.pid, signal.SIGKILL)
        process.wait(timeout=5)


def _run(command, emit, *, env=None, cancelled=lambda: False, capture=False):
    _check_cancelled(cancelled)
    tail = deque(maxlen=20)
    output = []
    reader_errors = []
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding='utf-8', errors='replace', env=env,
        start_new_session=os.name != 'nt')
    def read():
        try:
            for line in process.stdout:
                line = line.rstrip()
                tail.append(line)
                if capture:
                    output.append(line)
                else:
                    emit(line)
        except Exception as error:
            reader_errors.append(error)
        finally:
            process.stdout.close()
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        while process.poll() is None:
            _check_cancelled(cancelled)
            if reader_errors:
                raise reader_errors[0]
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
        reader.join(timeout=5)
        if reader.is_alive():
            raise RuntimeError('环境构建输出未关闭')
        if reader_errors:
            raise reader_errors[0]
        _check_cancelled(cancelled)
        if process.returncode:
            raise RuntimeError(f'环境构建失败，退出码 {process.returncode}；旧环境未变更\n'
                               + '\n'.join(tail)[-8192:])
        return '\n'.join(output) + ('\n' if output else '')
    except BaseException:
        _stop(process)
        raise
    finally:
        reader.join(timeout=5)


def build(env, force=False, emit=print, cancelled=lambda: False, needed_by=()):
    project = project_for(env)
    VENVS.mkdir(parents=True, exist_ok=True)
    with _build_lock(cancelled):
        registry = json.loads(REGISTRY.read_text(encoding='utf-8')) if REGISTRY.exists() else {}
        if not force:
            try:
                python_for(env)
            except RuntimeError:
                pass
            else:
                emit(f'{project.registry_key}: 当前锁定环境已就绪')
                return False
        target = VENVS / '.engine-builds' / (
            f'{env}-{project.platform}-{project.fingerprint}-{time.time_ns()}')
        target.parent.mkdir(exist_ok=True)
        uv_executable = shutil.which('uv')
        if uv_executable is None:
            for candidate in (ROOT / 'uv.exe', ROOT / 'uv'):
                if candidate.is_file():
                    uv_executable = str(candidate)
                    break
        if uv_executable is None:
            raise RuntimeError('自动构建引擎环境需要 uv，请安装或在引擎根放置 uv.exe')
        uv = [uv_executable, '--cache-dir', str(VENVS / '.uv-cache')]
        python = environment_python(target)
        temporary_dir = VENVS / '.build-tmp'
        temporary_dir.mkdir(exist_ok=True)
        def run(command, **kwargs):
            environment = {**os.environ, **kwargs.pop('env', {}),
                'TMP': str(temporary_dir), 'TEMP': str(temporary_dir), 'TMPDIR': str(temporary_dir),
                'UV_PYTHON_INSTALL_DIR': str(PYTHON_INSTALLS),
                'UV_PROJECT_ENVIRONMENT': str(target), 'UV_PYTHON_DOWNLOADS': 'automatic',
                'PYTHONUTF8': '1'}
            return _run(command, emit, cancelled=cancelled, env=environment, **kwargs)
        emit(f'{project.registry_key}: 自动准备 CPython {project.python_version}')
        run([*uv, 'venv', '--managed-python', '--python', project.python_version, str(target)])
        marker = target / '.atelier-building'
        marker.write_text('Building; not available for execution.\n')
        emit(f'{project.registry_key}: 按 uv.lock 安装完整依赖')
        run([*uv, 'sync', '--project', str(project.directory), '--locked', '--no-dev',
             '--no-install-project', '--managed-python', '--python', project.python_version])
        run([*uv, 'pip', 'check', '--python', str(python)])
        freeze = run([*uv, 'pip', 'freeze', '--python', str(python)], capture=True)
        (target / 'resolved.txt').write_text(freeze, encoding='utf-8')
        identity = json.loads(run([str(python), '-c',
            'import json,sys,platform; print(json.dumps({"version":platform.python_version(),'
            '"executable":sys.executable,"prefix":sys.prefix}))'], capture=True))
        if identity['version'] != project.python_version or Path(identity['prefix']).resolve() != target.resolve():
            raise RuntimeError('独立环境 Python 身份与项目声明不一致；拒绝发布')
        tool_paths = []
        if project.ffmpeg:
            from .assets import prepare_ffmpeg
            tool_paths = prepare_ffmpeg(project.ffmpeg, VENVS / '.assets',
                                        cancelled=cancelled, emit=emit)
        if project.browser:
            run([str(python), '-m', 'playwright', 'install', project.browser],
                env={'PLAYWRIGHT_BROWSERS_PATH': str(PROJECT_ROOT / 'engine-browser-assets')})
        _check_cancelled(cancelled)
        if project_for(env).fingerprint != project.fingerprint:
            raise RuntimeError('构建期间项目锁文件发生变更；候选环境未发布，请重新调用')
        marker.unlink()
        registry[project.registry_key] = {'python': str(python), 'fingerprint': project.fingerprint,
            'platform': project.platform, 'python_version': project.python_version,
            'project': str(project.directory), 'tool_paths': tool_paths, 'built_at': time.time(),
            # 谁要的这个环境：管线声明驱动时写管线 id，静态清单全建时为空数组。
            'needed_by': sorted({str(item) for item in needed_by if item})}
        temporary = REGISTRY.with_suffix('.new')
        temporary.write_text(json.dumps(registry, indent=2), encoding='utf-8')
        os.replace(temporary, REGISTRY)
        emit(f'{project.registry_key}: 独立环境已就绪 {target}')
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', action='append', choices=EXECUTION_PROFILES)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    # 手工维护命令：默认把可建清单全建一遍（预热的按需供给不走这里，
    # 见 control/environment_plan.py）。--check 只体检，不构建。
    profiles = args.env or list(EXECUTION_PROFILES)
    if args.check:
        failed = False
        for profile in profiles:
            try:
                print(profile, python_for(profile))
            except RuntimeError as error:
                print(error)
                failed = True
        return int(failed)
    discover_envs()
    for profile in profiles:
        build(profile, args.force)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
