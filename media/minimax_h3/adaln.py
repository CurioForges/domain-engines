"""H3 AdaLN 外置:预计算调制表 + 去噪时查表。**唯一改动 = 把各 block 的 adaln_proj 换成查表模块**,其余前向全走官方。

依据(diffusers 0.40 transformer_minimax_h3.py):
- ``block.adaln_proj(temb)`` 的输入只有 ``temb = time_embedder(time_proj(timestep))``,与画面内容无关;
- 返回 6 个 ``(num_t * 3, hidden)`` 张量,行布局 ``[t0_mod0, t0_mod1, t0_mod2, t1_mod0, ...]``;
- 去噪循环 ``transformer(timestep=unique_timesteps, ...)``,``unique_timesteps`` 来自去噪前就算好的 ``row_timestep_plan``。
所以:预计算阶段对每个时间步值算出每个 block 的 6×3 行(bf16),去噪阶段按本次 ``timestep`` 逐值取出、按序拼接。

缓存键 = 时间步的 float32 位模式(同一份 plan 张量,两阶段拿到的值逐位相同;不用浮点相等比较)。
"""
from __future__ import annotations

from typing import Iterable

import torch
from torch import nn

MODALITY_NUM = 3


def t_key(t: torch.Tensor) -> int:
    """单个时间步 → float32 位模式整数。"""
    return int(t.detach().to(torch.float32).cpu().view(torch.int32).item())


@torch.inference_mode()
def compute_table(transformer: nn.Module, timesteps: Iterable[torch.Tensor],
                  blocks: Iterable[int] | None = None) -> dict[int, list[torch.Tensor]]:
    """{时间步键: [每个 block 一个 (6, 3, hidden) CPU 张量]}。

    用官方模块现算:``time_proj`` → ``time_embedder`` → 各 block ``adaln_proj``,与官方前向同一条代码路径。
    ``transformer`` 只需含 ``time_proj`` / ``time_embedder`` / 各 block 的 ``adaln_proj``(其余可以不载)。
    """
    from diffusers.models.modeling_utils import get_parameter_dtype

    ts = torch.stack([t.reshape(()) for t in timesteps]).to(torch.float32)
    dev = next(transformer.time_embedder.parameters()).device
    temb = transformer.time_proj(ts.to(dev))
    temb = transformer.time_embedder(temb.to(get_parameter_dtype(transformer.time_embedder)))
    idx = list(blocks) if blocks is not None else range(len(transformer.transformer_blocks))
    per_block: list[torch.Tensor] = []
    for i in idx:
        proj = transformer.transformer_blocks[i].adaln_proj
        p_dev = next(proj.parameters()).device
        six = proj(temb.to(p_dev))                                   # 6 × (T*3, hidden)
        per_block.append(torch.stack(six).view(6, len(ts), MODALITY_NUM, -1).cpu())
    return {t_key(t): [pb[:, j] for pb in per_block] for j, t in enumerate(ts)}


class _Ctx:
    """本次前向的时间步(由 transformer 前向预钩子写入,各查表模块共享)。"""
    timestep: torch.Tensor | None = None


class CachedModulation(nn.Module):
    """``adaln_proj`` 的替身:按本次时间步查表,返回与官方逐位相同的 6 个张量。"""

    def __init__(self, block_idx: int, table: dict[int, list[torch.Tensor]], ctx: _Ctx) -> None:
        super().__init__()
        self.block_idx = block_idx
        self.table = table
        self.ctx = ctx

    def forward(self, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        ts = self.ctx.timestep
        if ts is None:
            raise RuntimeError("CachedModulation:未取得本次时间步(transformer 前向预钩子没挂上?)")
        rows = []
        for t in ts.reshape(-1):
            k = t_key(t)
            if k not in self.table:
                raise KeyError(f"调制表缺时间步 {float(t)}(预计算用的 plan 与本次去噪不一致)")
            rows.append(self.table[k][self.block_idx])               # (6, 3, hidden)
        six = torch.stack(rows, dim=1).to(temb.device)               # (6, T, 3, hidden)
        return tuple(six.reshape(6, -1, six.shape[-1]).unbind(0))


def install(transformer: nn.Module, table: dict[int, list[torch.Tensor]]) -> None:
    """把各 block 的 adaln_proj 换成查表模块,并挂前向预钩子取 ``timestep``。"""
    ctx = _Ctx()
    for i, blk in enumerate(transformer.transformer_blocks):
        blk.adaln_proj = CachedModulation(i, table, ctx)

    def _grab(_mod, args, kwargs):
        ctx.timestep = kwargs["timestep"] if "timestep" in kwargs else args[3]
        return None

    transformer.register_forward_pre_hook(_grab, with_kwargs=True)
