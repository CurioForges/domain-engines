"""C4 文件对象桥（engines 主进程）。

跨域调用传的是文件对象（``owner + virtual_path``）；worker 子进程没有内核连接，
因此由主进程在这里把对象解析成原生物理路径与显式格式，再交给 worker。

- 输入：``resolve_input`` → 物理路径 + 从 ``virtual_path`` 后缀/``file_type`` 推出的格式；
- 输出：``create_output`` 先在引擎自己的命名空间建空对象，拿到物理路径；
  工具直接写入该物理路径；``finish_output`` 用一次 ``get`` 刷新 size 并返回文件对象。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

# 逻辑后缀 → ffmpeg/soundfile 能用的格式名
_SUFFIX_FORMAT = {
    'mp4': 'mp4', 'm4v': 'mp4', 'mov': 'mov', 'mkv': 'matroska',
    'webm': 'webm', 'avi': 'avi', 'flv': 'flv', 'ts': 'mpegts',
    'mp3': 'mp3', 'm4a': 'mp4', 'wav': 'wav', 'flac': 'flac',
    'ogg': 'ogg', 'opus': 'opus', 'aac': 'adts',
    'jpg': 'mjpeg', 'jpeg': 'mjpeg', 'png': 'png', 'webp': 'webp',
}

# MIME 兜底（对象只带 file_type 时）
_MIME_FORMAT = {
    'video/mp4': 'mp4', 'video/quicktime': 'mov', 'video/webm': 'webm',
    'video/x-matroska': 'matroska', 'audio/wav': 'wav', 'audio/x-wav': 'wav',
    'audio/mpeg': 'mp3', 'audio/mp4': 'mp4', 'audio/flac': 'flac',
    'audio/ogg': 'ogg', 'image/jpeg': 'mjpeg', 'image/png': 'png',
    'image/webp': 'webp',
}


@dataclass(frozen=True)
class Resolved:
    """解析后的文件：原生路径 + 逻辑身份 + 显式格式。"""

    owner: str
    virtual_path: str
    physical_path: str
    file_type: str
    size: int
    format: str | None

    def ref(self) -> dict[str, str]:
        return {'owner': self.owner, 'virtual_path': self.virtual_path}


def is_ref(value: Any) -> bool:
    """文件对象引用：``{owner, virtual_path}``（允许附带其它元数据）。"""
    return (
        isinstance(value, dict)
        and isinstance(value.get('owner'), str)
        and isinstance(value.get('virtual_path'), str)
    )


def has_ref(value: Any) -> bool:
    """递归判断参数里是否含文件对象引用。"""
    if is_ref(value):
        return True
    if isinstance(value, dict):
        return any(has_ref(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return any(has_ref(item) for item in value)
    return False


def suffix_of(value: Any) -> str:
    """逻辑路径后缀（小写、无点）；非引用/无后缀返回空串。"""
    if is_ref(value):
        return Path(str(value['virtual_path'])).suffix.lstrip('.').lower()
    return ''


def format_of(meta: dict[str, Any]) -> str | None:
    """从文件对象的逻辑后缀或 ``file_type`` 推出显式格式。"""
    suffix = Path(str(meta.get('virtual_path') or '')).suffix.lstrip('.').lower()
    if suffix in _SUFFIX_FORMAT:
        return _SUFFIX_FORMAT[suffix]
    return _MIME_FORMAT.get(str(meta.get('file_type') or ''))


async def resolve_input(sdk: Any, value: Any, *, owner: str | None = None) -> Resolved:
    """把文件引用解析成物理路径；原生路径原样返回（迁移期兼容）。

    引用里通常已经带 ``physical_path``（``finish_output`` 写回时填的）。内核存储偶发
    拒绝 ``StorageObjectGet`` 时（实测：probe_media 解析 concat 产物时报
    ``DomainRequestError: execution_failed``），只要那个物理文件确实还在，就用引用里的
    元数据继续——一次元数据查询失败不该让整步失败。文件不在时照旧抛。
    """
    if is_ref(value):
        ref_owner = value.get('owner') or owner
        try:
            meta = await sdk.get_object(value['virtual_path'], ref_owner)
        except Exception:
            physical = str(value.get('physical_path') or '')
            if not physical or not Path(physical).exists():
                raise
            meta = {
                'owner': ref_owner,
                'virtual_path': value['virtual_path'],
                'physical_path': physical,
                'size': value.get('size'),
                'file_type': value.get('file_type'),
            }
        return Resolved(
            owner=meta['owner'], virtual_path=meta['virtual_path'],
            physical_path=meta['physical_path'], file_type=str(meta.get('file_type') or ''),
            size=int(meta.get('size') or 0), format=format_of(meta),
        )
    path = Path(str(value))
    suffix = path.suffix.lstrip('.').lower()
    return Resolved(
        owner=owner or '', virtual_path=str(value), physical_path=str(path),
        file_type='', size=0, format=_SUFFIX_FORMAT.get(suffix),
    )


async def create_output(sdk: Any, owner: str, virtual_path: str) -> Resolved:
    """在 ``owner`` 命名空间建一个空对象，返回可写的物理路径与显式格式。"""
    # 写一个空文件到 vfs → close 时自动 put；产物归本域（创建只写自己的命名空间）
    with open(f'vfs://{virtual_path}', 'wb'):
        pass
    meta = await sdk.get_object(virtual_path)
    return Resolved(
        owner=meta['owner'], virtual_path=meta['virtual_path'],
        physical_path=meta['physical_path'], file_type=str(meta.get('file_type') or ''),
        size=int(meta.get('size') or 0), format=format_of(meta),
    )


async def finish_output(sdk: Any, resolved: Resolved) -> dict[str, Any]:
    """工具写完物理文件后刷新元数据，返回文件对象（不含内核内部 object_id）。"""
    meta = await sdk.get_object(resolved.virtual_path, resolved.owner)
    return {
        'owner': meta['owner'],
        'virtual_path': meta['virtual_path'],
        'physical_path': meta['physical_path'],
        'size': int(meta.get('size') or 0),
        'file_type': str(meta.get('file_type') or ''),
    }
