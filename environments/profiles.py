"""Platform-specific locked engine projects, independent of model imports."""
from concurrent.futures import Future, TimeoutError
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import threading
import tomllib

EXECUTION_PROFILES = ('hf4-media', 'speech', 'indextts', 'hf5-media', 'flux-nunchaku', 'paddle-ocr', 'fara')
ROOT = Path(__file__).resolve().parents[3]
PROJECTS = Path(__file__).resolve().parent
_build_lock = threading.Lock()
_builds = {}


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


def ensure_python(profile, *, cancelled=lambda: False, emit=print):
    """Build a missing/stale locked project once; resume the original caller."""
    if cancelled():
        raise RuntimeError('引擎环境准备已取消')
    try:
        return python_for(profile)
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
            build(profile, emit=emit, cancelled=cancelled)
            pending.set_result(python_for(profile))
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
