"""spaCy 依赖与 sm 模型的按需自动补全。

CPU 轻量补齐：spaCy 包缺失时自动 pip 安装；语种模型缺失时从官方发布下载 wheel
解压到 ``<models_dir>/spacy/<模型名>``（与既定的纯文件检查口径一致）。
下载失败会让 ``ensure`` 抛错，调用方（split_support / SplitPredictorEngine）据此降级。
"""
from __future__ import annotations

import importlib.util
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

from ..base import models_dir

#: 与 split_predictor 的语种表保持一致（sm 模型含 tok2vec + parser）。
LANG_TO_MODEL: dict[str, str] = {
    'en': 'en_core_web_sm',
    'de': 'de_core_news_sm',
    'fr': 'fr_core_news_sm',
    'es': 'es_core_news_sm',
    'zh': 'zh_core_web_sm',
    'ja': 'ja_core_web_sm',
}

_SPACY_SUBDIR = 'spacy'

#: 部分语种模型额外依赖（wheel 里不打包，需 pip 安装）。
LANG_DEPENDENCIES: dict[str, tuple[str, ...]] = {
    'zh': ('spacy-pkuseg',),
    'ja': ('sudachipy', 'sudachidict_core'),
}
_DEP_MODULES: dict[str, str] = {
    'spacy-pkuseg': 'spacy_pkuseg',
    'sudachipy': 'sudachipy',
    'sudachidict_core': 'sudachidict_core',
}
#: 与 spaCy 3.8 系列兼容的 sm 模型版本；下载 404 时回退到 3.7.0。
_MODEL_VERSION = '3.8.0'
_MODEL_VERSION_FALLBACK = '3.7.0'
_RELEASE_URL = 'https://github.com/explosion/spacy-models/releases/download/{name}-{ver}/{name}-{ver}-py3-none-any.whl'


def spacy_available() -> bool:
    return importlib.util.find_spec('spacy') is not None


def ensure_spacy() -> None:
    """spaCy 缺失时自动安装（仅当前解释器环境）。"""
    if spacy_available():
        return
    subprocess.run(
        [sys.executable, '-m', 'pip', 'install', '--no-warn-script-location', 'spacy>=3.7,<4'],
        check=True, timeout=900,
    )


def model_dir(lang: str) -> Path | None:
    name = LANG_TO_MODEL.get(lang)
    return models_dir() / _SPACY_SUBDIR / name if name else None


def available(lang: str) -> bool:
    """模型包可用：wheel 解压后的包目录带 ``__init__.py`` + ``meta.json``。"""
    path = model_dir(lang)
    return bool(path is not None and (path / '__init__.py').is_file() and (path / 'meta.json').is_file())


def _download(name: str, version: str, target: Path) -> None:
    url = _RELEASE_URL.format(name=name, ver=version)
    wheel = target / f'{name}-{version}-py3-none-any.whl'
    urllib.request.urlretrieve(url, wheel)  # noqa: S310 - 固定官方发布地址
    try:
        with zipfile.ZipFile(wheel) as archive:
            archive.extractall(target)
    finally:
        wheel.unlink(missing_ok=True)


def ensure_model(lang: str) -> Path:
    """确保语种模型就绪并返回包目录；必要时下载解压官方 wheel。"""
    if lang not in LANG_TO_MODEL:
        raise ValueError(f'不支持的 spaCy 语种: {lang!r}')
    target = models_dir() / _SPACY_SUBDIR
    package = target / LANG_TO_MODEL[lang]
    if available(lang):
        return package
    target.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for version in (_MODEL_VERSION, _MODEL_VERSION_FALLBACK):
        if package.exists():
            import shutil
            shutil.rmtree(package, ignore_errors=True)
        try:
            _download(LANG_TO_MODEL[lang], version, target)
            if available(lang):
                return package
            last_error = RuntimeError(f'{package} 缺少 __init__.py/meta.json')
        except Exception as exc:  # noqa: BLE001 - 下载失败回退版本/抛给调用方
            last_error = exc
    raise RuntimeError(f'无法补全 spaCy 模型 {LANG_TO_MODEL[lang]}: {last_error}')


def load_dir(lang: str) -> Path | None:
    """spaCy 可加载的数据目录：wheel 包里带 config.cfg 的版本子目录。"""
    package = model_dir(lang)
    if package is None:
        return None
    for config in package.rglob('config.cfg'):
        return config.parent
    return None


def ensure_dependencies(lang: str) -> None:
    """按语种补装模型额外依赖（CJK 分词器等），缺失才安装。"""
    for requirement in LANG_DEPENDENCIES.get(lang, ()):
        module = _DEP_MODULES.get(requirement, requirement.replace('-', '_'))
        if importlib.util.find_spec(module) is not None:
            continue
        subprocess.run(
            [sys.executable, '-m', 'pip', 'install', '--no-warn-script-location', requirement],
            check=True, timeout=900,
        )


def ensure(lang: str) -> Path:
    """确保依赖/模型就绪，返回可传给 ``spacy.load`` 的数据目录。"""
    ensure_spacy()
    ensure_dependencies(lang)
    package = ensure_model(lang)
    return load_dir(lang) or package


def supported(lang: str) -> bool:
    """语种可用性：已具备模型，或可自动补全（下载成功）。"""
    if lang not in LANG_TO_MODEL:
        return False
    if available(lang):
        return True
    try:
        ensure(lang)
        return True
    except Exception:  # noqa: BLE001 - 缺网/缺依赖时降级，不阻断管线
        return False
