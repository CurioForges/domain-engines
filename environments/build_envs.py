"""Build the six engine execution profiles from their complete dependency locks.

Build into versioned directories. Existing environments are never cleared or removed.
Only a successful dependency check publishes a profile in the engine registry.
"""
from __future__ import annotations
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

from domains.engines.control.catalog import discover
from domains.engines.environments.profiles import EXECUTION_PROFILES, ROOT, python_for

HERE = Path(__file__).resolve().parent
VENVS = ROOT / '.venvs'
REGISTRY = VENVS / 'engine-environments.json'


def discover_envs():
    found = {profile: [] for profile in EXECUTION_PROFILES}
    for declaration in discover().values():
        found[declaration.env].append(declaration.name)
    return found


def req_file(env):
    if env not in EXECUTION_PROFILES:
        raise ValueError(f'未知环境: {env}')
    return HERE / f'requirements-{env}.txt'


def _run(command, emit, *, env=None):
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env)
    for line in process.stdout:
        emit(line.rstrip())
    if process.wait():
        raise RuntimeError(f'环境构建失败，退出码 {process.returncode}；旧环境未变更')


def build(env, force=False, emit=print):
    req = req_file(env)
    fingerprint = hashlib.sha256(req.read_bytes()).hexdigest()[:16]
    VENVS.mkdir(exist_ok=True)
    # Serialize builds, including registry publication, across CLI and on-demand callers.
    with (VENVS / '.engine-build.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        registry = json.loads(REGISTRY.read_text()) if REGISTRY.exists() else {}
        old = registry.get(env, {})
        if old.get('fingerprint') == fingerprint and Path(old['python']).exists() and not force:
            emit(f'{env}: 已是当前锁对应环境')
            return False
        suffix = fingerprint + (f'-{time.time_ns()}' if force else '')
        target = VENVS / '.engine-builds' / f'{env}-{suffix}'
        target.parent.mkdir(exist_ok=True)
        if not (target / 'bin/python').exists():
            _run(['uv', 'venv', '--no-config', '--python', '3.11', str(target)], emit)
        marker = target / '.atelier-building'
        marker.write_text('Building; not available for execution.\n')
        command = ['uv', 'pip', 'sync', '--no-config', '--index',
                   'http://debian.lan:3257/api/packages/Carnation/pypi/simple/',
                   '--index', 'https://pypi.org/simple', '--index-strategy', 'unsafe-best-match',
                   '--python', str(target / 'bin/python'), str(req)]
        _run(command, emit)
        _run(['uv', 'pip', 'check', '--python', str(target / 'bin/python')], emit)
        # Freeze the full resolved graph alongside the interpreter used for it.
        freeze = subprocess.check_output(['uv', 'pip', 'freeze', '--python', str(target / 'bin/python')], text=True)
        (target / 'resolved.txt').write_text(freeze)
        if env == 'hf4-media':
            _run([str(target / 'bin/python'), '-m', 'playwright', 'install', 'chromium'], emit,
                 env={**os.environ, 'PLAYWRIGHT_BROWSERS_PATH': str(ROOT / 'data/engine-browser-assets')})
        marker.unlink()
        registry[env] = {'python': str(target / 'bin/python'), 'fingerprint': fingerprint,
                         'manifest': str(req), 'built_at': time.time()}
        temporary = REGISTRY.with_suffix('.new')
        temporary.write_text(json.dumps(registry, indent=2))
        os.replace(temporary, REGISTRY)
        alias = VENVS / env
        if not alias.exists() or alias.is_symlink():
            next_alias = VENVS / (env + '.next')
            next_alias.symlink_to(target, target_is_directory=True)
            os.replace(next_alias, alias)
        emit(f'{env}: 环境就绪 {target}')
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env', action='append', choices=EXECUTION_PROFILES)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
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
    discover_envs()  # Validate all declarations before any package installation.
    for profile in profiles:
        build(profile, args.force)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
