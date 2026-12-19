"""Engine-owned message values: keep bulk image/array/tensor data outside protocol frames."""
from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4


class EngineData:
    def __init__(self, root, input_root=None, *, resolved_by_host=False):
        self.root = Path(root).resolve()
        self.resolved_by_host = resolved_by_host
        self.input_root = Path(input_root).resolve() if input_root is not None else self.root

    def new_file(self, suffix):
        self.root.mkdir(parents=True, exist_ok=True)
        return self.root / (uuid4().hex + suffix)

    def reference(self, kind, path, **meta):
        return {'$engine_data': kind, 'version': 1, 'path': str(path), **meta}

    def encode(self, value):
        if value is None or isinstance(value, (str, int, float, bool)):
            return value
        if isinstance(value, Path):
            return str(value)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            return self.encode(dataclasses.asdict(value))
        if hasattr(value, 'model_dump'):
            return self.encode(value.model_dump(mode='python'))
        if isinstance(value, dict):
            if not all(isinstance(key, str) for key in value):
                raise TypeError('引擎结果对象的键必须为字符串')
            if '$engine_data' in value:
                raise ValueError('$engine_data 为引擎域消息数据保留字段')
            return {key: self.encode(item) for key, item in value.items()}
        if isinstance(value, (list, tuple, Iterator)):
            return [self.encode(item) for item in value]
        family = type(value).__module__.split('.')[0]
        if family == 'numpy':
            import numpy as np
            if isinstance(value, np.generic):
                return self.encode(value.item())
            if isinstance(value, np.ndarray):
                path = self.new_file('.npy')
                np.save(path, value, allow_pickle=False)
                return self.reference('numpy', path)
        if family == 'torch':
            import numpy as np
            import torch
            if isinstance(value, torch.Tensor):
                tensor = value.detach().cpu().contiguous()
                path = self.new_file('.npy')
                # Raw bytes preserve bfloat16 as well as ordinary floating/integer dtypes, without pickle.
                np.save(path, tensor.reshape(-1).view(torch.uint8).numpy(), allow_pickle=False)
                return self.reference('torch', path, dtype=str(tensor.dtype).removeprefix('torch.'),
                                      shape=list(tensor.shape))
        if family == 'PIL':
            from PIL import Image
            if isinstance(value, Image.Image):
                path = self.new_file('.tiff')
                value.save(path, format='TIFF')
                return self.reference('image', path)
        raise TypeError(f'引擎结果缺少明确的数据编码: {type(value).__module__}.{type(value).__name__}')

    def decode(self, value):
        if isinstance(value, list):
            return [self.decode(item) for item in value]
        if not isinstance(value, dict):
            return value
        if '$engine_data' not in value:
            return {key: self.decode(item) for key, item in value.items()}
        if value.get('version') != 1:
            raise ValueError('不支持的引擎数据版本')
        path = Path(value['path']).resolve()
        if not (self.resolved_by_host or path.is_relative_to(self.root) or path.is_relative_to(self.input_root)):
            raise ValueError('引擎数据引用必须指向本域或消息来源域的授权产物目录')
        kind = value['$engine_data']
        if kind == 'llm-image' and self.resolved_by_host:
            return path
        if kind == 'image':
            from PIL import Image
            with Image.open(path) as image:
                image.load()
                return image.copy()
        if kind in ('numpy', 'torch'):
            import numpy as np
            data = np.load(path, allow_pickle=False)
            if kind == 'numpy':
                return data
            import torch
            dtype = getattr(torch, value['dtype'], None)
            if not isinstance(dtype, torch.dtype) or data.dtype != np.uint8:
                raise TypeError('无效的张量数据编码')
            if data.size == 0:
                if math.prod(value['shape']) != 0:
                    raise ValueError('空张量的形状与数据不匹配')
                return torch.empty(value['shape'], dtype=dtype)
            return torch.from_numpy(data).view(dtype).reshape(value['shape'])
        raise ValueError(f'未知引擎数据编码: {kind}')
