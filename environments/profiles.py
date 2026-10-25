"""Engine-owned execution profiles; importing this module never imports engines."""
from pathlib import Path
import json

EXECUTION_PROFILES = ('hf4-media', 'speech', 'indextts', 'hf5-media', 'flux-nunchaku', 'paddle-ocr')
ROOT = Path(__file__).resolve().parents[3]


def python_for(profile):
    if profile not in EXECUTION_PROFILES:
        raise ValueError(f'未知引擎环境: {profile}')
    registry = ROOT / '.venvs/engine-environments.json'
    entry = json.loads(registry.read_text()).get(profile) if registry.exists() else None
    if entry is None:
        raise RuntimeError(f'环境尚未构建并发布: {profile}')
    python = Path(entry['python'])
    target = python.parent.parent
    if not python.exists() or (target / '.atelier-building').exists():
        raise RuntimeError(f'执行环境未就绪: {profile}；请先运行 engines.build_envs')
    return python
