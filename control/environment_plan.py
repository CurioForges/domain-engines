"""按管线声明推导本次需要哪些引擎环境；纯计算，不触发构建、不 import 模型依赖。

链路：管线 ``DEFINITION['required_engines']``（处理器名）→ 管线域合并成
``engine_requirements`` → 本模块用 catalogue 的 ``handler → ENV`` 映射求并集
→ 需要构建的环境名集合。

工具类处理器（``probe_media``、``concat_audio``…）由引擎域自己的工具进程实现，
没有 ``ENV``；它们与 ``hf4-media`` 的引擎共用同一个环境，因此既不会单独出现，
也不该被当成"未知处理器"报错——它们本来就不带环境归属。
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field

MODE_ENV = 'ATELIER_ENV_PLAN'
MODE_AUTO = 'auto'        # 按管线声明构建（默认）
MODE_STATIC = 'static'    # 退回静态清单全建（回滚开关）

SOURCE_REQUIREMENTS = 'requirements'
SOURCE_NONE = 'none'


def mode(environ=None):
    """构建策略：声明驱动（默认）或静态全建（回滚）。"""
    raw = (os.environ if environ is None else environ).get(MODE_ENV, '')
    return MODE_STATIC if str(raw).strip().lower() == MODE_STATIC else MODE_AUTO


def handler_environments(declarations):
    """catalogue → ``{处理器名: 环境名}``；没有环境的声明被跳过。"""
    items = (declarations.items() if isinstance(declarations, Mapping)
             else ((getattr(item, 'handler', ''), item) for item in declarations))
    result = {}
    for handler, declaration in items:
        name = handler or getattr(declaration, 'handler', '')
        environment = getattr(declaration, 'env', '')
        if name and environment:
            result[name] = environment
    return result


def _names(values):
    return tuple(value for value in values if isinstance(value, str) and value)


def requirements_by_pipeline(snapshot):
    """从管线声明快照取出"哪个管线要哪些处理器"。

    优先读 ``engine_requirements``（新链路）；旧管线域会把 ``required_engines``
    从每个管线里摘掉，这时只能看 ``pipelines[]`` 里还剩什么。两者都没有就等于
    "没有任何管线声明需求"——不能因此退化成全建。
    """
    data = snapshot if isinstance(snapshot, Mapping) else {}
    by_pipeline = {}
    declared = data.get('engine_requirements')
    if isinstance(declared, Mapping):
        per_pipeline = declared.get('pipelines')
        if isinstance(per_pipeline, Mapping):
            for name, handlers in per_pipeline.items():
                if isinstance(name, str) and isinstance(handlers, (list, tuple)):
                    by_pipeline[name] = _names(handlers)
        if not by_pipeline:
            handlers = declared.get('engines')
            if isinstance(handlers, (list, tuple)):
                names = _names(handlers)
                if names:
                    by_pipeline['<declared>'] = names
    if not by_pipeline:
        for item in data.get('pipelines') or ():
            if not isinstance(item, Mapping):
                continue
            name, handlers = item.get('id'), item.get('required_engines')
            if isinstance(name, str) and isinstance(handlers, (list, tuple)):
                by_pipeline[name] = _names(handlers)
    return by_pipeline


def built(profiles=None):
    """已构建就绪的环境（读账本，不触发构建）。"""
    from domains.engines.environments.profiles import (
        EXECUTION_PROFILES, EnvironmentUnavailable, python_for,
    )
    result = []
    for profile in (EXECUTION_PROFILES if profiles is None else profiles):
        try:
            python_for(profile)
        except EnvironmentUnavailable:
            continue
        except Exception:  # noqa: BLE001 - 项目文件缺失等异常一律视为不可用
            continue
        result.append(profile)
    return tuple(result)


@dataclass(frozen=True)
class EnvironmentPlan:
    """一次规划的结果：全部是派生值，不改任何状态。"""

    needed: tuple = ()
    missing: tuple = ()
    skipped: tuple = ()
    unknown: tuple = ()
    source: str = SOURCE_NONE
    by_pipeline: dict = field(default_factory=dict)
    by_environment: dict = field(default_factory=dict)
    total: int = 0

    @property
    def has_requirements(self):
        return self.source == SOURCE_REQUIREMENTS

    def as_dict(self, *, pipelines=True):
        data = {'needed': list(self.needed), 'missing': list(self.missing),
                'skipped': list(self.skipped), 'unknown': list(self.unknown),
                'source': self.source, 'total': self.total}
        if pipelines:
            data['by_pipeline'] = {name: list(handlers)
                                   for name, handlers in self.by_pipeline.items()}
        return data

    def summary(self):
        """一行日志：需要几个、缺哪几个、跳过哪几个、哪个管线要的。"""
        if not self.has_requirements:
            return (f'[PLAN] 尚无管线声明需求，静态清单 {self.total} 个环境待命'
                    f'（mode={mode()}）')
        text = (f'[PLAN] 需要 {len(self.needed)}/{self.total} 个环境 {list(self.needed)}；'
                f'未建 {list(self.missing)}；跳过 {list(self.skipped)}')
        if self.unknown:
            text += f'；无环境归属的处理器 {len(self.unknown)} 个'
        detail = '，'.join(f'{name} 要 {"/".join(environments)}'
                          for name, environments in sorted(self.by_environment.items()))
        return f'{text}（{detail}）' if detail else text


def plan(snapshot, environments, profiles, ready=()):
    """按声明算需要哪些环境；``environments`` 是 ``handler → 环境`` 映射。

    ``environments`` 只包含有环境归属的处理器，所以工具类处理器会落到
    ``unknown``——它们不该被当成错误，调用方按数量看一眼即可。
    """
    profiles = tuple(profiles)
    required = requirements_by_pipeline(snapshot)
    ready = set(ready or ())
    by_environment = {}
    unknown = []
    for pipeline, handlers in required.items():
        for handler in handlers:
            environment = environments.get(handler)
            if environment is None:
                if handler not in unknown:
                    unknown.append(handler)
                continue
            by_environment.setdefault(environment, set()).add(pipeline)
    needed = [name for name in profiles if name in by_environment]
    # 声明指向可建清单之外的环境时也要带上：宁可多建一个也不能漏。
    needed.extend(sorted(set(by_environment) - set(needed)))
    return EnvironmentPlan(
        needed=tuple(needed),
        missing=tuple(name for name in needed if name not in ready),
        skipped=tuple(name for name in profiles if name not in set(needed)),
        unknown=tuple(unknown),
        source=SOURCE_REQUIREMENTS if required else SOURCE_NONE,
        by_pipeline={name: tuple(sorted(set(handlers)))
                     for name, handlers in required.items()},
        by_environment={name: tuple(sorted(pipelines))
                        for name, pipelines in by_environment.items()},
        total=len(profiles),
    )
