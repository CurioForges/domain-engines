import torch

# 注意: 原代码使用全局缓存 backwarp_tenGrid（dict），在 torch.compile 多实例场景下
# 多个 CUDA graph 共享同一个 key 会互相覆盖导致 RuntimeError。
# torch.compile 已将 linspace 等常量运算折叠进 Triton kernel，无需 Python 层缓存。


def warp(tenInput, tenFlow):
    flow_device = tenFlow.device
    h, w = tenFlow.shape[2], tenFlow.shape[3]
    tenHorizontal = torch.linspace(-1.0, 1.0, w, device=flow_device).view(
        1, 1, 1, w).expand(tenFlow.shape[0], -1, h, -1)
    tenVertical = torch.linspace(-1.0, 1.0, h, device=flow_device).view(
        1, 1, h, 1).expand(tenFlow.shape[0], -1, -1, w)
    grid = torch.cat([tenHorizontal, tenVertical], 1).to(tenFlow.dtype)

    tenFlow = torch.cat([tenFlow[:, 0:1, :, :] / ((w - 1.0) / 2.0),
                         tenFlow[:, 1:2, :, :] / ((h - 1.0) / 2.0)], 1)

    g = (grid + tenFlow).permute(0, 2, 3, 1)
    return torch.nn.functional.grid_sample(
        input=tenInput, grid=g, mode='bilinear',
        padding_mode='border', align_corners=True,
    )
