"""Platform-specific locked engine projects, independent of model imports."""
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import threading
import tomllib

EXECUTION_PROFILES = ('hf4-media', 'speech', 'indextts', 'hf5-media', 'flux-nunchaku', 'paddle-ocr', 'fara', 'ui-venus', 'h3')
# 注意：这是**可建清单**（本平台发布了锁文件的环境），不是"必建清单"。
# 该建哪些由管线声明决定，见 control/environment_plan.py；静态全建只是回滚开关
# （ATELIER_ENV_PLAN=static）与手工维护命令 build_envs.py --env 的默认值。
# 发布包以启动目录为引擎根：.venvs、sdk、模型缓存都落在可写根下。
# 开发态未设置 ATELIER_ROOT 时沿用源码目录结构。
_runtime = os.environ.get('ATELIER_ROOT', '').strip()
if _runtime:
    RUNTIME_ROOT = Path(_runtime).expanduser().resolve()
    ROOT = RUNTIME_ROOT / 'engine-root'
    PROJECT_ROOT = RUNTIME_ROOT / 'data'
    PROJECTS = ROOT / 'domains' / 'engines' / 'environments'
    CODE_ROOT = ROOT / 'engine-code'
    CATALOG_PATH = ROOT / 'engine-catalog.json'
else:
    # Source-tree development keeps the historical layout.
    RUNTIME_ROOT = Path(__file__).resolve().parents[3]
    ROOT = RUNTIME_ROOT
    PROJECT_ROOT = RUNTIME_ROOT / 'data'
    PROJECTS = Path(__file__).resolve().parent
    CODE_ROOT = ROOT / 'engine-code'
    CATALOG_PATH = ROOT / 'engine-catalog.json'

_build_lock = threading.Lock()
_builds = {}
_sdk_checked = {}


class EnvironmentUnavailable(RuntimeError):
    """The selected locked project has no matching ready interpreter."""


def platform_tag():
    system, machine = platform.system(), platform.machine().lower()
    if system not in ('Linux', 'Windows') or machine not in ('x86_64', 'amd64'):
        raise RuntimeError(f'尚不支持当前引擎平台: {system}/{machine}')
    return ('windows' if system == 'Windows' else 'linux') + '-x86_64'


@dataclass(frozen=True)
class EnvironmentProject:
    profile: str
    platform: str
    directory: Path
    python_version: str
    fingerprint: str
    browser: str | None = None
    ffmpeg: dict | None = None

    @property
    def registry_key(self):
        return f'{self.profile}/{self.platform}'


def project_for(profile):
    if profile not in EXECUTION_PROFILES:
        raise ValueError(f'未知引擎环境: {profile}')
    tag = platform_tag()
    directory = PROJECTS / profile / tag
    files = [directory / name for name in ('pyproject.toml', 'uv.lock', '.python-version')]
    missing = [path.name for path in files if not path.is_file()]
    if missing:
        raise RuntimeError(f'引擎平台项目尚未发布: {profile}/{tag}，缺少 {", ".join(missing)}')
    declared = tomllib.loads(files[0].read_text(encoding='utf-8'))
    python_version = files[2].read_text().strip()
    if not re.fullmatch(r'3\.\d+\.\d+', python_version):
        raise ValueError(f'{directory}/.python-version 必须声明完整 Python 版本')
    expected = declared['project']['requires-python']
    if expected != f'=={python_version}':
        raise ValueError(f'{directory}: requires-python 必须与 .python-version 的精确版本一致')
    settings = declared.get('tool', {}).get('atelier', {}).get('environment', {})
    if settings.get('platform') != tag:
        raise ValueError(f'{directory}: 项目平台声明与目录不一致')
    digest = hashlib.sha256(tag.encode())
    for path in files:
        digest.update(path.name.encode() + b'\0' + path.read_bytes() + b'\0')
    return EnvironmentProject(profile, tag, directory, python_version,
        digest.hexdigest()[:16], settings.get('browser'),
        declared.get('tool', {}).get('atelier', {}).get('ffmpeg'))


def environment_python(target):
    return Path(target) / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')


def python_for(profile):
    project = project_for(profile)
    registry = ROOT / '.venvs/engine-environments.json'
    entries = json.loads(registry.read_text(encoding='utf-8')) if registry.exists() else {}
    entry = entries.get(project.registry_key)
    if entry is None:
        raise EnvironmentUnavailable(f'环境尚未构建并发布: {project.registry_key}')
    if (entry.get('fingerprint') != project.fingerprint
            or entry.get('platform') != project.platform
            or entry.get('python_version') != project.python_version):
        raise EnvironmentUnavailable(f'环境版本与当前锁文件不一致: {project.registry_key}')
    python = Path(entry['python'])
    if not python.is_file() or (python.parent.parent / '.atelier-building').exists():
        raise EnvironmentUnavailable(f'执行环境未就绪: {project.registry_key}')
    return python


def tool_paths_for(profile):
    project = project_for(profile)
    entries = json.loads((ROOT / '.venvs/engine-environments.json').read_text(encoding='utf-8'))
    return entries[project.registry_key].get('tool_paths', [])


def _runtime_sdk_wheel():
    """变体 sdk/ 目录里版本最新的 atelier_sdk wheel。"""
    candidates = [p for p in (ROOT / 'sdk').glob('atelier_sdk-*.whl') if p.is_file()]
    if not candidates:
        return None

    def version_key(path):
        try:
            return tuple(int(part) for part in path.name.split('-')[1].split('.'))
        except (IndexError, ValueError):
            return (0,)

    return max(candidates, key=version_key)


def _ensure_runtime_sdk(python, *, emit=print):
    """引擎 worker 环境必须能 import atelier_sdk（模块级日志器）。

    环境重建会清掉后装的 wheel，所以在每次取得解释器后校验一次版本；缺失或过旧则补装。
    探测结果按 (解释器, wheel mtime) 缓存，正常路径只多一次 import。
    """
    wheel = _runtime_sdk_wheel()
    if wheel is None:
        raise RuntimeError('缺少 sdk/atelier_sdk-*.whl，无法为引擎环境安装日志 SDK')
    key = (str(python), wheel.stat().st_mtime)
    if _sdk_checked.get(key):
        return
    expected = wheel.name.split('-')[1]
    probe = subprocess.run(
        [str(python), '-c', 'import atelier_sdk;print(atelier_sdk.__version__)'],
        capture_output=True, text=True, timeout=120)
    if probe.returncode == 0 and probe.stdout.strip() == expected:
        _sdk_checked[key] = True
        return
    uv = shutil.which('uv')
    if not uv:
        raise RuntimeError('引擎环境缺少 atelier-sdk，且未找到 uv 无法补装')
    emit(f'{Path(python).parents[1].name}: 安装 atelier-sdk {expected}')
    result = subprocess.run(
        [uv, 'pip', 'install', '--python', str(python), '--no-deps', str(wheel)],
        capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f'安装 atelier-sdk {expected} 失败: {result.stderr[-400:]}')
    _sdk_checked[key] = True


def ensure_python(profile, *, cancelled=lambda: False, emit=print, needed_by=()):
    """Build a missing/stale locked project once; resume the original caller."""
    if cancelled():
        raise RuntimeError('引擎环境准备已取消')
    try:
        python = python_for(profile)
        _ensure_runtime_sdk(python, emit=emit)
        return python
    except EnvironmentUnavailable:
        pass
    project = project_for(profile)
    key = (project.registry_key, project.fingerprint)
    with _build_lock:
        try:
            return python_for(profile)
        except EnvironmentUnavailable:
            pass
        pending = _builds.get(key)
        owner = pending is None
        if owner:
            pending = _builds[key] = Future()
    if owner:
        try:
            from .build_envs import build
            emit(f'{project.registry_key}: 开始准备 Python {project.python_version} 与锁定依赖')
            build(profile, emit=emit, cancelled=cancelled, needed_by=needed_by)
            built = python_for(profile)
            _ensure_runtime_sdk(built, emit=emit)
            pending.set_result(built)
        except BaseException as error:
            pending.set_exception(error)
        finally:
            with _build_lock:
                if _builds.get(key) is pending:
                    del _builds[key]
    while True:
        if cancelled():
            raise RuntimeError('引擎环境准备已取消')
        try:
            return pending.result(timeout=0.2)
        except TimeoutError:
            if pending.done():
                raise
