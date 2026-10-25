"""Pyannote 3 检查点在 Torch 2.6 的精确类型许可，不关闭 weights_only。"""
def loading_context():
    import torch
    from torch.torch_version import TorchVersion
    from pyannote.audio.core.task import Problem, Resolution, Specifications
    return torch.serialization.safe_globals([TorchVersion, Problem, Resolution, Specifications])
