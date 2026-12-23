# MiniMax H3 视频生成引擎:实现方案(草案 v1,2026-09-28)

> 状态:**方案已由实测验证可行**(实验脚本与逐项实测日志见 `atelier-studio/tmp/h3/`,`PLAN.md` 为完整记录),尚未引擎化。
> 本篇是 engines 域自己的设计,不进项目宪法。项目宪法照常适用:重引擎只准管线内用(M8)、不常驻(M9)、
> 载模型一律引擎类(M7)、显式失败(B3)、禁裸 print(M10)。
>
> 实施顺序(用户定):**先记方案(本篇)→ ② 摸能力上限 → ③ 首尾帧模式 → ① 正式引擎化**。②③ 的结论回写本篇 §8;
> **去噪阶段最终方案见 §10**(双卡序列并行 + 磁盘分组卸载,上限约 5.8 万行 = 768p×8s)。

## 1. 定位

**文字(+ 可选首尾帧 / 参考素材)→ 带立体声音轨的短视频**的通用生成引擎。模型 = MiniMax H3(Hailuo 3.0 开源版,2026-08-03):
33B 单流 DiT + Qwen3-VL-32B 编码器 + 视频 VAE + 音频 VAE;24fps、5–15 秒、画布边长为 32 的倍数,视频与音频在同一个去噪循环里联合生成。

三种工作流(官方 `MiniMaxH3Blocks`,由输入自动选择,调用方不选模式):

| 工作流 | 输入 | DiT 分区 | 本期 |
|---|---|---|---|
| `t2va` | 文字 | `transformer`(FL2VA) | ✅ 已跑通 |
| `fl2va` | 文字 + 首帧和/或尾帧 | `transformer`(FL2VA) | ③ 待测 |
| `ref2va` | 文字 + 有序参考(≤9 图、≤3 视频、≤3 音频) | `transformer_ref`(Ref2VA) | 以后(需另下 21G + 4 步 LoRA) |

## 2. 核心原则(来自图片引擎 `qwen_image21`,用户明确要求照做)

1. **按阶段拆成独立的重引擎**。每个阶段独占两张卡、按层切分(两卡凑 32G),跑完即退出子进程,显存完整回收;阶段之间只传 CPU 张量 / 可 pickle 对象。
2. **系统内存不参与**:不做 CPU 卸载;载入按张量从 safetensors 直接上卡,内存只经过单个张量(本机 31G 与生产共用,生产高峰 27G)。
3. **流程逻辑全走官方代码**:官方 t2va/fl2va/ref2va 工作流本就是按阶段组织的子步骤,引擎只做「挑子步骤 + 换组件 + 传 `PipelineState`」。
   非官方处只允许 §5 列出的四处,每处都有对拍测试。

## 3. 阶段拆分(实测显存,864×480、124 帧、8 步 LoRA)

| 阶段 | 引擎(拟) | 官方子步骤 | 载入 | 耗时 | 显存 卡0/卡1 |
|---|---|---|---|---|---|
| ① 编码 | `H3TextEncodeEngine` | `text_encoder`(fl2va 另有关键帧的视觉输入) | Qwen3-VL int8,50 层,切在 23 层 | 20s | 13.1 / 12.4G |
| ② 准备 | (编排器进程内,只要调度器) | `denoise.no_keyframe_anchors / prepare_layout / prepare_latents / set_timesteps` | 无 GPU 权重 | 0.1s | — |
| ②' 调制表 | `H3ModulationEngine` | —(AdaLN 外置,§5.1) | time_embedder + 50 个 AdaLN(int8,两卡各半) | 10s | 6.1 / 6.1G |
| ③ 去噪 | `H3DenoiseEngine` | `denoise.denoise / after_denoise` | DiT 核心 int8(无 AdaLN)+ 可选 LoRA,切在 24 块 | 25s/次 | 13.8 / 12.6G |
| ④ 解码 | `H3DecodeEngine` | `decode.video / decode.audio` | 视频 VAE fp32 + 音频 VAE(同卡) | 60s | 11.7G / — |
| (fl2va)关键帧编码 | 并入 ④ 的 VAE 引擎(encode 方法)或独立,③ 定 | `keyframe vae encode` | 视频 VAE | 待测 | 待测 |

编排器 `VideoGenEngine`(同 `ImageGenEngine`):自身不载权重、`VRAM_GB=0`、`ENV="h3"`(要算官方的画布/帧数口径);
依次 `with` 各阶段引擎。**批量按阶段批处理**:N 条请求 → 一次编码 N 条 → 各自准备、调制表取时间步并集一次算完 →
核心只载一次、逐条去噪 → VAE 只载一次、逐条解码。

跨阶段传递:`PipelineState`(CPU 张量)+ **调度器对象**(有状态,`set_timesteps` 在准备阶段做过;去噪必须用同一实例,
可 pickle 随状态传递;不能在去噪阶段重跑准备,因为 `prepare_latents` 会从随机数发生器抽噪声)。

## 4. 权重(共享 `checkpoints/minimax_h3/`,生产与开发同一份)

| 组件 | 文件 | 来源 | 大小 |
|---|---|---|---|
| DiT(非剪枝 int8_convrot) | `comfy/diffusion_models/minimax_h3_fl2va_int8_convrot.safetensors` | Comfy-Org/MiniMax-H3 | 34.04G |
| 编码器(int8_convrot,50 层) | `comfy/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors` | Comfy-Org/MiniMax-H3 | 27.14G |
| 加速 LoRA(8 步) | `comfy/loras/minimax_h3_fl2v_turbo_8step_v1.0_comfyui_bf16.safetensors` | Comfy-Org/MiniMax-H3 | 1.96G |
| 视频 VAE(fp32,diffusers) | `base/vae/` | MiniMaxAI/MiniMax-H3 rev 42ed227e | 10.4G |
| 音频 VAE(diffusers) | `base/audio_vae/` | 同上 | 0.61G |
| 分词器/处理器/调度器/各组件 config | `base/{tokenizer,processor,scheduler,audio_scheduler,transformer,text_encoder}/` 小文件 | 同上 | <0.1G |

- 为什么用 Comfy 的 int8 而不是官方 bf16:官方全套 144G,Comfy int8 约 67G;运行时两者都是 int8,差别只在下载与盘占用。
  **不用剪枝版 DiT**:剪枝版的 AdaLN 是秩 8 截断 + 网格插值的近似(curve form),非剪枝版保留满秩 AdaLN,由我们精确预计算。
- 所有文件 sha256 与 HF 记录逐一核对过(清单在 `tmp/h3/comfy_sha256.json`、`official_vae_sha256.json`,引擎化时并入代码常量)。
- **兜底下载**(本地缺失时):走 ModelScope 镜像 + 多连接分段 + sha256 校验(本机到 HF 约 1MB/s/连接且间歇超时,到 MS 约 40MB/s),
  写入与本地载入**同一目录**;校验不过显式失败,不留正式文件。进程开头 `HF_HUB_OFFLINE=1`(须在导入 HF 库之前)。
- ⚠ 官方 `modular_model_index.json` 把每个组件来源写死为 `"MiniMaxAI/MiniMax-H3"`,`load_components` 会联网下载到默认 HF 缓存
  (实测曾写了 4.8G)→ **禁用 `load_components`**,一律本地 `from_pretrained` + `update_components`。

## 5. 非官方处(只有这四处,各有对拍)

| # | 改动 | 为什么 | 验证 |
|---|---|---|---|
| 5.1 | **AdaLN 外置**:各块 `adaln_proj` 换成查表模块 `CachedModulation`,调制表在 ②' 阶段按 `row_timestep_plan` 的全部时间步预算好 | AdaLN 13B 只依赖时间步、与画面无关;外置后去噪阶段 DiT 只需约 20G(int8),两卡装得下 | 小配置随机初始化:与官方前向**逐位一致**(CPU、GPU);缺时间步显式 KeyError |
| 5.2 | **Comfy int8 → diffusers 映射**:`KitchenInt8Linear`(调 comfy-kitchen `int8_linear`,与 ComfyUI 同一调用);qkv 保持融合 → `attn.to_qkv`;fc1 两半对调;其余改名调官方 `convert_transformer_key` | 用 Comfy 发布的 int8 权重 | 逐块对拍 ComfyUI 自己的 DiTBlock:块 0/49 余弦 0.9997–0.99997;**反例**(fc1 不对调)跌到 0.686 |
| 5.3 | **编码器截断**:最终 norm 换恒等;替换 diffusers 模块级 `get_qwen3vl_prompt_embeds`(官方版在层数 ≤ 50 时报错) | Comfy 文件只存 50 层,H3 要第 50 层未归一化输出 | 对拍 ComfyUI 编码器:token 序列完全一致,输出余弦 0.99997,最差单 token 0.9992 |
| 5.4 | **LoRA 旁路** `LoraBypass`:`base(x) + (alpha/rank)·B(A(x))`,原地 `addmm_`;fc1 的 lora_B 行随之对调 | int8 权重合入 LoRA 再量化会引入二次误差 | 键全覆盖、无多余键(否则显式报错);出片画质验证 |

引擎化时,5.1/5.2 的小配置测试并入 engines 的 `tests/`(无需真权重);真权重对拍脚本(需 ComfyUI 参照环境)留作手工回归工具。

## 6. 运行时要点(实测踩过的坑)

- comfy-kitchen 的 CUDA 算子在「当前 CUDA 设备」上执行;两卡切分时须 `with torch.cuda.device(x.device)`(ComfyUI 单卡,碰不到)。
- accelerate `set_module_tensor_to_device` 不传 `dtype` 会把值强转成骨架参数原 dtype(骨架默认 fp32)。
- 不能 `from_config(cfg)` 不套 `init_empty_weights` 去取缓冲:会在 CPU 上按 fp32 实分配 33B(约 132G)。
- diffusers `get_parameter_dtype` 先看 parameter 再看 buffer:int8 层把 bias 注册为 Parameter,AdaLN 才能取到 bf16。
- 视频 VAE 须 fp32 + `requires_grad_(False)`(官方解码自带 fp16 autocast;不关梯度时 autocast 缓存每层 fp16 副本,权重存两份 → OOM)。
- 官方两个解码步骤共用管线执行设备,且默认 latents 已在该设备 → 两个 VAE 同卡,解码前把 latents 搬过去。
- `get_workflow(...)` 返回扁平子步骤表,键名带点号(`denoise.set_timesteps` 等)。

## 7. 对外接口(2026-10-05 三模式统一后)

```python
with VideoGenEngine() as gen:
    r = gen.infer(prompt: str, output: str,                          # output = 输出前缀(不含扩展名)
                  first_frame=None, last_frame=None,                 # 给了即 fl2va(PIL 或路径)
                  references=None,                                   # 参考图列表 → ref2va(不可与首尾帧同用)
                  width: int = 1920, height: int = 1088,             # 64 的倍数;第一遍在一半画布上生成
                  num_frames: int = 192,                             # 24fps,向上取官方 17n+5,120–360
                  seed: int = 0, auto_instruction: bool = True,      # fl2va 自动补官方关键帧对齐指令(首行)
                  reference_short_edge: int = 768,                   # 参考图短边(官方缺省 2048 会撑爆视觉塔)
                  refine_start=None,                                 # 修整起点 σ,缺省 REFINE_SIGMA = 0.8(须在 LoRA 网格上)
                  max_rows=None, resume_from=None,                   # 测试工具:临时容量上限 / 从存下的潜变量接着修整
                  refine_mode="lora", first_pass="official", ...)   # "adaptive" = 自研自适应步长(非官方,缺省不用)
    # → {"video": mp4(已封装立体声), "audio": wav, "last_frame": 无损末帧 png, "width", "height", "num_frames",
    #    "seconds", "sample_rate", "rows", "mode", "timings", "pass1", "refine_sigmas", "windows", "denoise_workers"}
```

- 三种工作流同一条链路(§11),模式只决定条件;第一遍序列超容量显式 `ValueError`,修整阶段超容量自动切窗。
- 续接:上一段的 `last_frame` 直接作下一段 `first_frame`(无损 PNG,避免 h264 误差逐段累积)。
- 未实现:视频 / 音频参考(官方 diffusers 支持 `MiniMaxH3VideoReference` / `AudioReference`)、`infer_batch`。
- **非双卡(单卡官方最低显存方式,10-05 用户定:附加能力,能跑就行,不做实机验证)**:`_common.dual_gpu()` 按可见卡数判定,恰好两张走定稿布局;其余照 diffusers MiniMax-H3 文档 Memory 节的消费级 / 12–16G 配方——权重留在主机内存、按需搬上 cuda:0:文本编码器 `.model` 逐层流式(`leaf_level`, `use_stream`)、DiT 逐块流式(`block_level`、每组 1 块)、视频 VAE 逐层不开流式、调制表只给载入的子模块挂逐层卸载、音频 VAE 与潜空间放大直接上卡;去噪单进程、官方默认注意力;不预检容量、修整不切窗,显存不够即显式 OOM。官方提示主机内存需约 75G(int8)。
- **10-05 删除的选项**(用户定,均有实测依据,见 §11):多级超分(384p 起步)、基础模型修整(`refine_mode="base"`)、
  序列并行方式开关(`cp_mode`,只留定稿的 Ring)、官方 50 步第一遍(`turbo=False`);`refine_steps` 改为与变体无关的
  `refine_start`(σ)。去噪引擎里"挂不挂 LoRA"保留(自适应步长要用基础模型)。

## 8. ②③ 实测结论(2026-09-29)

### 8.1 能力上限(8 步 LoRA,DiT 切分点 24,单步走官方去噪子步骤)

| 画布 | 5.2 秒(124 帧) | 10.1 秒(243 帧) | 14.4 秒(345 帧,官方上限内最长) |
|---|---|---|---|
| 864×480 | ✅ 15,415 行,24.8s/步,峰值 13.8/12.6G | ❌ 29,986 行 OOM | ❌ 42,476 行 OOM |
| 1344×768 | ❌ 37,726 行 OOM | ❌ 73,402 行 OOM | ❌ 103,982 行 OOM |

- 帧数约束(官方):`17n+5` 且 120–360 帧 → 5.0–15.0 秒;最长可用 345 帧 = 14.4 秒。
- 瓶颈在**卡 0**:常驻权重 11.2G(24 块 + refiner bf16 1.5G + 嵌入 + LoRA),激活只剩约 4.5G。约 1.5 万行是现实现的上限。
- **现阶段接口上限 = 约 1.5 万行**(864×480 × 5 秒、576×576 × 5 秒等),超出显式报错,不自动降档。
- 提升上限的方向(见 §8.3):省卡 0 的激活显存,不动数学。
- 解码上限未测成(测试脚本泄漏已修),以后补。

### 8.2 首尾帧(fl2va):用途 = 同镜头续接,延长输出时长

> 用户定:首尾帧是为了**延长生成时长**——上一段末帧作下一段首帧,同一镜头续接;不是换场。

- **续接已跑通**(`tmp/h3/chain.py`):3 段 × 5.17 秒 → **15.4 秒**长镜头(864×480,每段约 5.3 分钟)。
  接缝处帧差与段内一致(无跳变、无停顿),狐狸的位置、姿态、步伐与跟拍方向都连续;首帧还原 PSNR 33dB。
  续接必须用**无损末帧**(mp4 解码帧会带 h264 误差逐段累积);拼接时去掉续接段第 0 帧,音频裁掉开头 1/24 秒。
- **问题 1:构图逐段漂移**(镜头一段比一段推近)——单帧首帧不含运动信息,每段重新决定镜头运动。
- **问题 2:音频接缝**——每段音频独立生成,接缝处响度可跳 17dB。
- 对策候选(待定):提示词锁定镜头;**Ref2VA 以上一段视频(含原声)为参考续接**(官方文档用法,运动与声音都有上下文;需另下 21G);
  音频接缝交叉淡化 + 响度对齐(后处理)。
- 其他已验证:关键帧 VAE 编码 8.5s(现载完整 VAE,引擎化改只载编码器);视觉塔映射(同权重两边 fp32:0.99988 / deepstack ≥ 0.99996)。
- 旁证(非目标用法):白底立绘作首帧 → 开头约 1 秒白底渐显;首尾两端内容差异大(尾帧无主体)→ 换场靠约 1 秒叠化。

### 8.3 显存:沿用"按阶段拆分、各阶段独占显存"(用户定;续接测完前暂缓)

> 不在计算内部做按行分块之类的改动(曾提出,被否)。原则同图片引擎:凡不需要每一步都在卡上的东西,拆成独立阶段预先算好。

- 已拆:AdaLN(13B)→ 调制表阶段。
- 下一个可拆:**文本支路**(`context_embedder` + `token_refiner`,bf16 约 1.6G,全在卡 0)——只吃文本嵌入,不依赖时间步与潜变量,
  每步输出相同 → 并入编码阶段预算,去噪阶段查表。卡 0 常驻 11.2G → 约 9.6G,重排切分点后每卡多约 1G 给激活。
- 预期:上限约 1.5 万行 → 2 万行上下(480p 约 6–7 秒)。768p(3.8 万行起)靠拆分仍达不到——去噪阶段剩下的只有 50 个块本身。
  更长时长靠 §8.2 的续接。
- **实测:去噪阶段磁盘分组卸载(diffusers 官方 `apply_group_offloading`,每组 1 块、流式预取、权重放磁盘)**,单卡即可:
  1.56 万行 26–29s/步(显存 5.1G,比两卡慢约 10%,磁盘约 0.8GB/s 为瓶颈);**3.02 万行 74s/步(7.6G)、3.80 万行 = 768p×5s 108s/步(8.9G)
  均可跑**(两卡方案这两档 OOM)。每步一次 2–5s 冷读深坑来自"其余模块"组(含 token_refiner)→ 拆出文本支路后会变浅。
  这与"系统内存不参与"原则的关系:权重在磁盘,进程常驻内存约 4G;但组文件会进页缓存(约 22G,可回收)。是否采用待用户定。
- **实测:双卡序列并行(diffusers `ContextParallelConfig`,Ring + `_native_cudnn`)+ 每卡磁盘分组卸载**:
  768p×5s(3.8 万行)72.7s/步(比单卡快 1.49×,每卡 8.5G);**768p×8s(5.8 万行)130.7s/步,驱动专用显存 14.76G/卡 = 实际上限**;
  768p×10s(7.4 万行)已溢出到系统内存(用户确认,289s/步里约 60% 耗在溢出);768p×14.4s(10.4 万行)溢出 8.5G,慢 ≥12 倍。
  判断溢出看**专用显存是否用尽**;"共享 GPU 内存"含锁页主机内存(实测锁页 2G → +2.1G),不能单独当判据。
  WSL 前提:`NCCL_CUMEM_ENABLE=0`、`NCCL_P2P_DISABLE=1`、每进程只露一张卡(绕 diffusers 0.40 分组卸载丢设备编号的 bug);
  卡间通信约 1GB/s(无 P2P,PCIe ×2 / ×1)。上限测试与正式运行都应关闭驱动的系统内存回退(显式 OOM)。
- 序列行数构成(总预算共享):目标视频 = 潜变量帧 ×(宽/32)×(高/32);音频 = 40Hz×时长×2;文本(含关键帧/参考图的视觉 token);
  条件潜变量(每张关键帧 1 个潜变量帧)。**t2va / fl2va 中目标视频占绝大部分**;**Ref2VA 的参考图按 2048 短边编码(每张 4096–7300 行)、
  参考视频与目标视频同口径**——参考可比目标还大。

## 10. 去噪阶段最终方案(2026-09-29 实测定稿,用户确认)

**双卡序列并行 + 每卡磁盘分组卸载**,取代 §3 里"两卡按层切分"的去噪阶段。其余阶段(编码、调制表、解码)仍按 §3。

| 项 | 定稿 |
|---|---|
| 权重 | 去噪阶段不常驻:diffusers 官方 `apply_group_offloading`(block_level、每组 1 块、`use_stream=True`、**`record_stream=True`**、`offload_to_disk_path`),每卡按块从磁盘/页缓存流式搬入;组文件首次生成 23G、之后复用。**磁盘 + 流式不开 record_stream 会输出噪点**(diffusers 0.40 磁盘卸载漏了同步,下一组预取覆盖正在使用的权重;实测余弦 0.18 → 开后 1.000000) |
| 建模 | 从 Comfy int8 文件 **mmap 零拷贝**建模(不占进程常驻内存);fc1 用原生 [gate; up] 顺序的 SwiGLU,与"两半对调"数学等价 |
| 并行 | diffusers 官方 `ContextParallelConfig(ring_degree=2, ring_anything=True)` + `enable_parallelism`;注意力后端 `_native_cudnn`(Ring 需 LSE,native SDPA 不支持) |
| 进程 | 每卡一个进程(torchrun / 等价的双子进程),NCCL |
| WSL 前提 | `NCCL_CUMEM_ENABLE=0`(否则首次通信 Cuda failure 999)、`NCCL_P2P_DISABLE=1`(两卡无 P2P);**每进程 `CUDA_VISIBLE_DEVICES` 只露自己那张卡**(绕 diffusers 0.40 分组卸载"其余模块"组丢设备编号的 bug) |
| 状态 | 去噪前把 PipelineState 里所有张量搬到本卡(分组卸载不像 accelerate 分卡钩子那样自动搬回);调度器实例随状态传递 |

**实测(8 步加速 LoRA 口径,每步耗时;两卡结果一致)** ——⚠ 下表在 record_stream 缺失的 bug 下测得(速度/显存需按修复后复核);
注意力后端 cuDNN 与 SDPA 在 bf16 下单次前向相对差约 10–13%(50 块累积),属后端数值差,画质以出片为准。

| 序列 | 相当于 | 每步 | 驱动专用显存/卡 | 结论 |
|---|---|---|---|---|
| 3.8 万行 | 768p × 5.2s | 72.7s | — (PyTorch 8.5G) | ✅ |
| **5.8 万行** | **768p × 8.0s** | **130.7s** | **14.76G / 16G** | ✅ **上限(留约 1.2G 余量)** |
| 7.4 万行 | 768p × 10.1s | 289s | 16G 满 | ❌ 已溢出到系统内存(应有约 179s,约 60% 耗在溢出) |
| 10.4 万行 | 768p × 14.4s | ≥ 2h | 满 + 溢出 8.5G | ❌ 慢 ≥ 12 倍 |

- **修复 record_stream 后同等量级全流程出片正常**(768p×8s:A 约 1 分钟、B 去噪 130.4s/步 × 8 = 17.8 分钟、C 解码 3.1 分钟,共约 22 分钟)。
  驱动专用显存 15.11 / 15.91G(record_stream 延后回收,+约 1.15G)、未溢出。
  **接口上限 = 容量极限 5.8 万行 = 768p × 8 秒,不留余量**(用户定:上限就是容量极限);480p 按行数约 14 秒(待实测)。更长靠 §8.2 续接。
- 解码阶段两处必要改动:解码完即把 VAE 权重移回 CPU 再做官方的像素还原(768p×8s 的 fp32 视频张量约 2.4G);视频/音频解码拆成两个子管线。
- 耗时约按行数 1.36 次方增长;双卡相对单卡磁盘卸载快约 1.5 倍(卡间通信约 1GB/s、每卡都要读全部权重、GPU0 功耗墙)。
- **系统内存回退**:NVIDIA Windows/WSL 驱动默认在专用显存用尽后溢出到系统内存、不报 OOM,任务慢十几倍并吃满主机内存 →
  正式运行应在 NVIDIA 控制面板把"CUDA - 系统内存回退策略"设为不回退(显式失败);溢出判据 = **专用显存峰值是否用尽**,
  "共享 GPU 内存"含锁页主机内存(实测锁页 2G → +2.1G),不能单独当判据。监测:`tmp/h3/test_cp_one.sh`(WSL 调 powershell 读性能计数器)。
- 硬件现状(影响速度):GPU0 PCIe 实际 ×2、GPU1 负载时 ×1(均支持 ×8);GPU0 满载 90–94°C、顶 70W 功耗墙降频。

## 9. 实施状态(2026-09-29,分支 feat/h3-video-engine,未提交)

包 `engines/media/minimax_h3/`:

| 文件 | 内容 | 宪法归类 |
|---|---|---|
| `_common.py` | 路径、权重清单(sha256/大小由已校验清单生成)、`ensure_weights`(缺则 `base.fetch_http_segmented` 分段断点续传+校验)、官方子步骤名、`sub_pipeline`、`snap_frames`、`align_instruction` | FRAMEWORK_HELPERS |
| `kitchen_linear.py` | comfy-kitchen int8 Linear / LoRA 旁路 / SwiGLU | FRAMEWORK_HELPERS |
| `adaln.py` | AdaLN 表预计算 + 查表调制 | FRAMEWORK_HELPERS |
| `_vendor/convert.py` | diffusers v0.40.0 官方键名转换原样拷贝(Apache-2.0) | VENDORED |
| `encode.py` | `H3TextEncodeEngine`(26G,两卡切 23 层)· `H3KeyframeEncodeEngine`(11G) | 引擎 |
| `dit.py` | `H3ModulationEngine`(12.3G)· `H3DenoiseEngine`(32G;子进程内 torchrun 双卡 CP + 磁盘分组卸载,§10) | 引擎 |
| `decode.py` | `H3DecodeEngine`(13.5G;视频/音频两子管线,落盘 mp4/wav/末帧 png) | 引擎 |
| `video_gen.py` | `VideoGenEngine` 编排(VRAM 0;CPU 做关键帧缩放/准备/容量检查) | 引擎 |

- `base.py`:新增 `fetch_http_segmented`;修 `_describe_infer` 对 int 键 dict 崩溃。
- 卸载分组缓存:`checkpoints/minimax_h3/offload_groups/<lora>`,清单不符自动整目录重建。
- 测试 `tests/test_minimax_h3.py`:h3 环境 5/5(AdaLN 逐位一致、缺时间步报错、帧数取整、对齐指令、清单大小);主环境跳过 2 项。
- 宪法扫描:engines 域 0 违规。

引擎级实测(主环境 `.venv` 调 `VideoGenEngine`,864×480×124 帧,8 步):

| 用例 | 行数 | 编码 | 关键帧 | 调制 | 去噪 | 解码 | 总计 | 结果 |
|---|---|---|---|---|---|---|---|---|
| e1 t2va | 15,532 | 25.0 | — | 13.8 | 285.5 | 76.7 | 401s | 画面正确 |
| e2 fl2va(e1 末帧续接) | 16,395 | 28.9 | 11.8 | 14.5 | 262.2 | 81.2 | 399s | 接缝同构图同姿态,动作按提示词延续;自动补 I2VA 指令生效 |

去噪 worker 每卡峰值约 5G(磁盘卸载)。未做:768p×8s 走引擎全链(已在 §10 脚本链路实测 22 分钟跑通)、ref2va、管线接入。

## 11. 主路线定稿:544p LoRA + 潜空间 2× 超分 → 1920×1088(2026-09-30,用户确认)

**t2va / fl2va / ref2va 统一走这条(2026-10-05 用户定:三种模式不做区分,一样的链路输出)**:目标一半画布(960×544)
用加速 LoRA 一遍生成 → `H3LatentUpscaleEngine` 2× → 1920×1088 上从 σ 0.8 修整到 0(超容量按时间窗切块,钉 5 帧)→ 低显存解码。
模式只决定条件:纯文本 / 关键帧 / 参考图在两个画布上各编码一次,修整时关键帧、参考图与上一窗口钉住帧一样作条件行钉住
(官方对关键帧与参考用同一套加噪 0.999 + 全程钉住,"the same recipe either way")。DiT / LoRA 按变体:FL2VA + 8 步 LoRA
(σ 0.8 = 末尾 2 步 0.8 → 0.632 → 0)、Ref2VA + 4 步 LoRA(σ 0.8 = 末尾 1 步 0.8 → 0)。
统一后实测(10-05,1920×1088×124 帧,种子 0,`tmp/h3/unify/`):t2va 从同一份 544p 潜变量放大修整,与统一前**逐位相同**;ref2va 4 张城堡参考图 865s(第一遍 2.8 万行、修整 3 窗),参考元素全部保持;fl2va 以主链路成片无损末帧续接 1106s,首帧还原 PSNR 36.9 dB、开头帧差低于全片中位(接缝无跳变)——续接的提示词须写本镜头的延续,复用 t2va 提示词会按其 Shot 1 切景。
缺省验证(官方复现样例提示词、8 秒、全缺省):总 1555s ≈ 26 分钟(第一遍 490 · 超分 13 · 修整 3 窗 613 · 解码 391),
窗口接缝帧差不高于全片中位数,画面同尺寸对比细节明显多于 768p 各方案。

**为什么是 544p**:当前 LoRA(lightx2v FL2VA Turbo 8-step v1.0,文件 sha256 `2339acdf…`)的**训练分辨率是 544p**
(混合比例,训练 shift 12/3)。同一 LoRA 在 384p 起步时稳定性比值 1.79,换到 544p 为 1.59(官方参考 1.24);
lightx2v 另有 **768p 训练版**(8-step v1.0 768p,shift **6/3**,其 Studio 在用),以及 Ref2VA 8-step v1.0 768p。
**10-04/05 实测 768p 训练版**(官方样例、种子 0、1344×768×124 帧原生一遍,对比 544p 版同条件):面部明显更清楚、细节闪烁 0.391 vs 0.478(新口径,越小越稳),一遍 831s。但用户定主链路(1088p)已达标、所有模式统一走主链路 →该选项不进引擎(补丁留 `tmp/h3/lora768_eval/lora768_option.patch`)。

**评估方法**(见 tmp/h3/PLAN.md):① 同帧同区域同尺寸 1:1 裁切并排看(主依据);② 稳定性比值 = 细节区连续帧差 ÷ 全画面
连续帧差(越近 1 越稳,扣掉运镜快慢);③ DOVER 技术质量分(ICCV 2023,**S-Lab 非商业许可**,仅本地评估)。
**DOVER 只作底线检查**:官方 768p 与其缩到 544p 得分完全相同(-0.0227)、1088p 原尺寸反被判低——它在高分段分不出细节多少。

**实测否掉的方向**(官方复现样例、种子 0,均有数据):
| 方向 | 结论 |
|---|---|
| 384p 起步 + 超分 | 384p 低于任何训练分辨率,闪烁最重(1.79) |
| 基础模型(不挂 LoRA)修整 | 同尺寸 / 放大后修整都只会把 LoRA 的锐利细节"重画软"(544p:σ0.6 修整 96%→94%,σ0.2 持平但耗时翻倍) |
| 基础模型官方 50 步第一遍 | 最稳(1.41 / 修整后 1.52),但 384p 一遍 17 分钟 |
| 自研自适应步长:细节增幅控制(+官方步长 3 倍上限) | 20 步达官方 50 步的稳定性,清晰度更低 |
| 自研自适应步长:误差控制(Euler/Heun 之差,整体 + 细节层) | 收紧容差不收敛、清晰度最低;修整位置也不胜官方网格,H3 上"多走步 ≠ 更清晰"。框架与模型无关,留作其他模型 |
| 注意力后端 cuDNN vs 官方默认(Ulysses 可用默认) | 画面与稳定性无可测差别 |
| 视频编码 CRF 23 | 皮肤 / 石墙的"斑驳"主要来自低码率编码(无损末帧干净)→ **已改 CRF 14**(10-04,见下) |

**Comfy / 官方对照**:ComfyUI 官方模板缺省 1344×768 原生一遍、基础模型 20 步 + `res_multistep`(二阶多步求解器),
开 LoRA 时 8 步;模型用剪枝 int8 + nvfp4 编码器(精度不高于我们)。LightX2V 参考配置:768p、8 步、shift 6/3、无 CFG、AdaLN 缓存。

**成片编码(2026-10-04,用户定 CRF 14)**:官方 `encode_video` 写死 x264 缺省(CRF 23 / medium、不开放参数)。
`decode._encode_mp4` 与官方同构(libx264、yuv420p、逐帧、音频走 diffusers 同一组 helper),只改 CRF 14 / preset slow + faststart。
主路线缺省样例(1920×1088×8 秒)对无损帧:CRF 23 38.84 dB / 4.5MB → CRF 14 41.88 dB / 15.5MB(约 15 Mbps);
yuv420p 无损 45.5 dB、同 CRF 换 yuv444p 只 +0.5 dB → 损失主因是码率不是色度采样;2× 裁切 CRF 14 与无损难分。
真实路径(引擎子进程解码同一潜变量)核对:wav 逐字节、AAC 逐样本、无损末帧均与官方版相同。评估脚本 `tmp/h3/encode_eval/`。
