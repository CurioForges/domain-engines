"""Build the engines runtime without shipping engine source files.

Outputs:
  <engine-root>/engine-catalog.json   public declarations from AST discovery
  <engine-root>/engine-code/domains/engines/**/*.pyc
  <engine-root>/engine-code/domains/engines/media/indextts/**  vendored IndexTTS tree (source, not compiled)
"""
from __future__ import annotations

import argparse
import os
import py_compile
import shutil
import sys
from dataclasses import asdict
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--repo-root', required=True)
    parser.add_argument('--engine-root', required=True)
    args = parser.parse_args()

    repo = Path(args.repo_root).resolve()
    out = Path(args.engine_root).resolve()
    source = repo / 'domains' / 'engines'
    code = out / 'engine-code'
    code.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(repo))
    from domains.engines.control.catalog import discover

    declarations = discover(source)
    catalog = out / 'engine-catalog.json'
    import json
    catalog.write_text(
        json.dumps({'engines': [asdict(item) for item in declarations.values()]},
                   ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8', newline='\n')

    skip_parts = {
        '__pycache__', 'tests', 'indextts', '.git', '.github', '.venv',
        'packaging', 'docs', '.pytest_cache', '.mypy_cache', '.ruff_cache',
    }
    skip_files = {'.gitignore', '.gitmodules', '.gitattributes'}

    compiled = 0
    for path in sorted(source.rglob('*.py')):
        parts = path.relative_to(source).parts
        if any(part in skip_parts for part in parts) or path.name in skip_files:
            continue
        target = code / 'domains' / 'engines' / Path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        py_compile.compile(
            str(path), cfile=str(target.with_suffix('.pyc')),
            doraise=True, optimize=2,
        )
        compiled += 1
    assets = 0
    for path in sorted(source.rglob('*')):
        if not path.is_file() or path.suffix == '.py':
            continue
        parts = path.relative_to(source).parts
        if any(part in skip_parts for part in parts) or path.name in skip_files:
            continue
        target = code / 'domains' / 'engines' / Path(*parts)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        assets += 1

    # media/indextts 是 vendored 子模块（IndexTTS-2 声纹克隆），运行时由引擎子进程
    # 按 ``media/indextts_tts.py::_REPO_DIR`` 导入,不是本域源码,所以不参与 pyc 编译,
    # 但必须原样进包:缺了它 IndexTTSEngine 在 load 阶段就抛"子模块未初始化"。
    vendor = source / 'media' / 'indextts'
    vendored = 0
    if vendor.is_dir():
        skip_vendor = {'__pycache__', '.git', '.github', '.pytest_cache', '.mypy_cache', '.ruff_cache'}
        dest = code / 'domains' / 'engines' / 'media' / 'indextts'
        for path in sorted(vendor.rglob('*')):
            if not path.is_file():
                continue
            parts = path.relative_to(vendor).parts
            if any(part in skip_vendor for part in parts):
                continue
            target = dest / Path(*parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            vendored += 1

    print(f'catalog={catalog} entries={len(declarations)} pyc={compiled} assets={assets} vendored={vendored}')


if __name__ == '__main__':
    main()
