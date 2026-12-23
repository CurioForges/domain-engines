"""(只在 h3 专属环境的引擎子进程里被导入)KitchenInt8Linear:承载 Comfy 发布的 int8(可选 convrot)权重,前向调 comfy-kitchen 的 int8_linear。

调用与 ComfyUI ``comfy/ops.py`` 的量化分支逐字相同:``ck.int8_linear(x, qdata, scale, bias, x.dtype, convrot=..., convrot_groupsize=...)``。
权重布局(Comfy 文件):``weight`` int8 [out, in](convrot 时按输入维 256 一组 Hadamard 旋转过)、``weight_scale`` f32 [out, 1](按行)、
``comfy_quant`` = JSON 字节串 {"format": "int8_tensorwise", "convrot": bool, "convrot_groupsize": int}。
按行 scale → 重排输出行(qkv 拆分、fc1 两半对调)不影响量化;旋转作用在输入维,也不受影响。
"""
from __future__ import annotations

import json

import torch
from torch import nn


def parse_quant(raw: torch.Tensor) -> dict:
    """``comfy_quant`` 张量(uint8 字节)→ dict。"""
    return json.loads(bytes(raw.to(torch.uint8).tolist()).decode("utf-8"))


class KitchenInt8Linear(nn.Module):
    def __init__(self, qdata: torch.Tensor, scale: torch.Tensor, bias: torch.Tensor | None,
                 quant: dict) -> None:
        super().__init__()
        if quant.get("format") != "int8_tensorwise":
            raise ValueError(f"不支持的量化格式 {quant}(只接 int8_tensorwise)")
        if qdata.dtype != torch.int8 or scale.dtype != torch.float32 or scale.shape != (qdata.shape[0], 1):
            raise ValueError(f"int8 权重形状/类型不符:qdata {qdata.dtype}{tuple(qdata.shape)} "
                             f"scale {scale.dtype}{tuple(scale.shape)}")
        self.register_buffer("qdata", qdata)
        self.register_buffer("scale", scale)
        # bias 注册成 **Parameter**(不求梯度):diffusers 的 get_parameter_dtype 先看 parameter、再看 buffer,
        # 取第一个浮点类型当"这层的计算精度"。只有 buffer 时会取到 fp32 的 scale,AdaLN 就会把 silu(temb) 转成 fp32
        # 喂进来(官方与 ComfyUI 都是 bf16)。带 bf16 bias 的层(AdaLN)据此正确取到 bf16。
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.convrot = bool(quant.get("convrot", False))
        self.groupsize = int(quant.get("convrot_groupsize", 256))
        self.in_features, self.out_features = qdata.shape[1], qdata.shape[0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        import comfy_kitchen as ck
        shape = x.shape
        # kitchen 的 CUDA 算子在"当前 CUDA 设备"上执行(ComfyUI 单卡,不会碰到);两卡切分时
        # cuda:1 上的层被调用时当前设备仍是 cuda:0 → dlpack 跨设备报错。显式切到输入所在设备。
        with torch.cuda.device(x.device):
            y = ck.int8_linear(x.reshape(-1, shape[-1]), self.qdata, self.scale, self.bias, x.dtype,
                               convrot=self.convrot, convrot_groupsize=self.groupsize)
        return y.reshape(*shape[:-1], self.out_features)

    def extra_repr(self) -> str:
        return f"{self.in_features}→{self.out_features} int8 convrot={self.convrot}/{self.groupsize}"


class LoraBypass(nn.Module):
    """LoRA 旁路:``base(x) + scale · B(A(x))``。不改被包的层(int8 权重合入 LoRA 再量化会引入二次量化误差)。

    Comfy 通用 LoRA 格式:``lora_A`` [rank, in]、``lora_B`` [out, rank]、``alpha`` 标量;scale = alpha / rank × strength。
    """

    def __init__(self, base: nn.Module, a: torch.Tensor, b: torch.Tensor, scale: float) -> None:
        super().__init__()
        self.base = base
        self.register_buffer("lora_a", a)
        self.register_buffer("lora_b", b)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        with torch.cuda.device(x.device):
            low = torch.nn.functional.linear(x.to(self.lora_a.dtype), self.lora_a)       # [..., rank],很小
            # 原地累加:不生成与输出同尺寸的临时张量(fc1 输出约 0.8G,写成 y + B(low)*s 会多出两份)
            y2 = y.view(-1, y.shape[-1])
            y2.addmm_(low.reshape(-1, low.shape[-1]).to(y.dtype), self.lora_b.t().to(y.dtype), alpha=self.scale)
            return y

    def extra_repr(self) -> str:
        return f"rank={self.lora_a.shape[0]} scale={self.scale:g}"


class NativeSwiGLU(nn.Module):
    """按原生 fc1 的 [gate; up] 顺序计算 up · silu(gate)——与"两半对调 + diffusers SwiGLU"数学等价(已逐位对拍),免对调复制。"""

    def __init__(self, proj: nn.Module) -> None:
        super().__init__()
        self.proj = proj

    def forward(self, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        gate, up = self.proj(x).chunk(2, dim=-1)
        return up * nn.functional.silu(gate)
