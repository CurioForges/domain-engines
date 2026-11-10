"""Discover this domain's BaseModel declarations without importing model dependencies."""
from __future__ import annotations

import ast
import importlib
import importlib.util
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class EngineDeclaration:
    module: str
    name: str
    handler: str
    description: str
    env: str = ""
    cpu_only: bool = False
    vram_gb: float = 0.0
    model_parallel: bool = False
    multi_stage: bool = False
    deprecated: str = ""

    def load(self):
        from domains.engines.base import BaseModel
        import inspect
        cls = getattr(importlib.import_module(self.module), self.name)
        if not issubclass(cls, BaseModel) or inspect.isabstract(cls):
            raise TypeError(f"不是可执行的 BaseModel: {self.module}.{self.name}")
        return cls

    def public(self):
        return {**asdict(self), "target": "engines." + self.handler,
                "availability": "declared_not_runtime_verified"}


def catalog_path():
    raw = os.environ.get('ATELIER_ENGINE_CATALOG', '').strip()
    return Path(raw).expanduser().resolve() if raw else None


def load_catalog(path=None):
    path = Path(path or catalog_path() or '')
    if not path.is_file():
        raise FileNotFoundError(f'引擎目录不存在: {path}')
    data = json.loads(path.read_text(encoding='utf-8'))
    entries = data.get('engines') if isinstance(data, dict) else data
    if not isinstance(entries, list):
        raise ValueError('引擎目录必须是数组')
    found = {}
    for item in entries:
        declaration = EngineDeclaration(
            module=str(item['module']), name=str(item['name']), handler=str(item['handler']),
            description=str(item.get('description', '')), env=str(item.get('env', '')),
            cpu_only=bool(item.get('cpu_only', False)), vram_gb=float(item.get('vram_gb', 0)),
            model_parallel=bool(item.get('model_parallel', False)),
            multi_stage=bool(item.get('multi_stage', False)),
            deprecated=str(item.get('deprecated', '')),
        )
        if declaration.handler in found:
            raise ValueError(f'重复引擎处理器: {declaration.handler}')
        found[declaration.handler] = declaration
    return found


def discover(root=None):
    # 发布包只带 catalog JSON；源码/AST 扫描仅用于开发与构建期生成。
    published = catalog_path()
    if published is not None:
        return load_catalog(published)
    root = Path(root or Path(__file__).resolve().parents[1])
    nodes = {}
    for path in sorted(root.rglob('*.py')):
        rel = path.relative_to(root)
        if any(p in {'base', 'indextts', 'rife_hdv3', '__pycache__'} for p in rel.parts):
            continue
        module = 'domains.engines.' + '.'.join(rel.with_suffix('').parts)
        tree = ast.parse(path.read_text(encoding='utf-8-sig'), filename=str(path))
        package = module.rsplit('.', 1)[0]
        imports = {}
        for node in tree.body:
            if isinstance(node, ast.ImportFrom):
                name = '.' * node.level + (node.module or '')
                resolved = importlib.util.resolve_name(name, package) if node.level else name
                for item in node.names:
                    imports[item.asname or item.name] = resolved + '.' + item.name
            elif isinstance(node, ast.Import):
                for item in node.names:
                    imports[item.asname or item.name.split('.')[0]] = item.name if item.asname else item.name.split('.')[0]
        local = {n.name for n in tree.body if isinstance(n, ast.ClassDef)}
        for node in tree.body:
            if not isinstance(node, ast.ClassDef) or node.name.startswith('_'):
                continue
            parents = []
            for base in node.bases:
                if isinstance(base, ast.Subscript):
                    base = base.value
                text = ast.unparse(base)
                first, *tail = text.split('.')
                parent = module + '.' + first if first in local else imports.get(first, first)
                parents.append('.'.join([parent, *tail]))
            nodes[module + '.' + node.name] = (module, node, parents)
    known = {'domains.engines.base.BaseModel', 'domains.engines.base.model.BaseModel'}
    selected = {}
    while True:
        added = False
        for key, (module, node, parents) in nodes.items():
            if key in known or not any(parent in known for parent in parents):
                continue
            known.add(key); added = True
            abstract = any(ast.unparse(d).endswith('abstractmethod') for fn in node.body
                           if isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)) for d in fn.decorator_list)
            if abstract:
                continue
            values = {}
            for item in node.body:
                targets = item.targets if isinstance(item, ast.Assign) else [item.target] if isinstance(item, ast.AnnAssign) else []
                for target in targets:
                    if isinstance(target, ast.Name) and target.id in ('ENV', 'CPU_ONLY', 'VRAM_GB', 'MODEL_PARALLEL', 'MULTI_STAGE', 'DEPRECATED'):
                        values[target.id] = ast.literal_eval(item.value)
            env = values.get('ENV', '')
            from domains.engines.environments.profiles import EXECUTION_PROFILES
            if env not in EXECUTION_PROFILES:
                raise ValueError(f'引擎缺少有效 ENV: {node.name}')
            handler = node.name
            if handler in selected:
                raise ValueError(f'处理器命名冲突: {handler}')
            selected[handler] = EngineDeclaration(module, node.name, handler,
                                                   ast.get_docstring(node) or '', env, bool(values.get('CPU_ONLY', False)),
                                                   float(values.get('VRAM_GB', 0)), bool(values.get('MODEL_PARALLEL', False)),
                                                   bool(values.get('MULTI_STAGE', False)), str(values.get('DEPRECATED', '')))
        if not added:
            return selected
