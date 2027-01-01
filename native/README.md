# 新引擎域原生底层

[工单 #1](https://github.com/CurioForges/domain-engines/issues/1) 的首阶段实现位于本目录，可作为 Rust 库使用，也可通过独立 CLI 运行真实模型。实现复用了业主提供的 `src.zip` 中的六个 Rust 适配器、C++ 桥、执行会话、计算单元计划和 ONNX 发现代码。原始运行包提供上游库、头文件、模型及验收输入。实际验收使用本目录重新编译的桥接 DLL。

## 模块与调用契约

| 职责 | 实现 |
| --- | --- |
| 处理器边界 | `Processor` 定义文本、音频、图像、视频、全模态向量、全模态语言、通用推理七种身份。模型资产声明适用入口，调用通过 `model` 选择资产。标准入口的业务参数与注册留待契约评审。 |
| 模型资产与资源调度 | `Engine::register` 登记资产并验证计划，`Engine::run` 为一次调用持有租约，`Engine::open_session` 把租约交给宿主。调用按计划依赖加载计算单元，逐阶段卸载未标为驻留的单元。 |
| 原生后端 | `BackendController` 提供桥接加载与能力描述，`ExecutionSession` 掌管原生句柄、加载、推理和销毁。原生参数由所属桥接解释。ONNX 发现识别已导出的单输入、可按张量名称连接的线性计算单元。 |

普通单次和普通流式都调用 `Engine::run`，会话单次和会话流式都调用 `ModelLease::run`。单次调用仍可观察进度。流式调用同步交付原生字节块，消费速度直接约束生产速度。文本 token 可能跨 UTF-8 边界，消费端应拼接字节再解码。最终返回各步骤原生结果。当前流式支持带原生增量回调的单步骤资产。

`retain_units` 指定在同一租约内跨调用保留的权重。调用失败或停止后释放已载入单元，随后的会话调用可重新载入。关闭或失效调用 `ModelLease::invalidate`，先标记失效，再等待在途原生调用返回，然后销毁权重句柄。后续调用得到关闭错误。宿主拥有会话身份及失效通知，租约管理本地资源。llama.cpp 每次推理创建新上下文，保留的模型权重可复用，会话历史由调用者提供。

`StopToken::stop` 可由另一线程或观察回调调用。llama.cpp 提供实际生成 token 数及最大 token 上限，CPU 计算使用上游取消回调，GPU 路径在解码之间响应停止。whisper.cpp 使用上游进度、段落及停止回调。其余桥接在阶段边界响应停止，在原生调用返回前继续持有资源。模型加载目前没有中断接口。回调在调用线程同步执行，回调内可用 `StopToken`，同步调用同一租约的其他方法会等待当前调用完成。同一路径的桥接 DLL 保持载入到进程退出，权重由原生 handle 独立销毁。实测 Windows 上提前卸载 CPU 桥接 DLL 会导致进程访问异常。

Windows 宿主内存由系统查询。`auto_device_units` 让调度器在单元加载时调用适配器的自动放置策略。当前 llama.cpp 策略通过本身实际可见的设备库存选择可用显存最多的一张 CUDA 卡，实际装载由后端决定。显式多卡由计划中的 `placement` 指定。llama.cpp 接受原生 `load_mode`（如 `mmap`）、`n_gpu_layers`、`offload_kqv` 及 KV cache 的 `type_k` / `type_v`，模型权重精度由所选 GGUF 决定。卸载会回收对应原生权重句柄，驱动仍可保留其上下文分配。

### 后端接入契约

现有六个适配器分别位于 `src/backends/<模块>/`。每个模块的 Rust 入口实现 [BackendControl](src/backends/interface.rs)，声明放置与计算单元能力，可以提供自动放置、模型计划发现等策略。C++ 桥实现 [内部 ABI v2](src/backends/atelier_backend_abi.h)，管理原生库、参数解析、计算执行和资源句柄。ABI v2 要求 `atelier_backend_contract` 导出真实的加载与执行参数，以及独立的进度、协作停止、流式增量标志。各桥的参数声明同时驱动未知字段拒绝和自描述。模型资产可补充具体模型的输入约束或示例。原生输出保持各后端的结构。

扩展时添加独立模块，在 [后端注册表](src/backends/mod.rs) 增加一条登记并配置相应的 CMake 目标及上游依赖。原生调度通过 [统一入口](src/scheduler.rs) 选择适配器和管理租约。CUDA 选卡归 llama.cpp 模块，ONNX 发现和张量名字匹配归 ONNX 模块。处理器身份与后端注册表独立。

## Windows 构建与复现

原生桥接构建使用已编译的上游依赖。以下命令从 `native/` 执行。验收环境为 Windows x64 10.0.26300、Rust/Cargo 1.97.1、VS 2026 Build Tools MSVC 19.50.35721、CMake 4.1.1、Windows SDK 10.0.26100。CUDA 验证使用两张 RTX 2000 Ada（每张约 16 GiB）及 NVIDIA 驱动 621.47。

```powershell
$bundle = 'G:/Atelier-runtime/Domains/EnginesRust'
$vs = 'C:/Program Files (x86)/Microsoft Visual Studio/18/BuildTools'
& "$vs/Common7/Tools/Launch-VsDevShell.ps1" -Arch amd64 -HostArch amd64 -SkipAutomaticLocation
$cmake = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/CMake/bin/cmake.exe"
$ninja = "$vs/Common7/IDE/CommonExtensions/Microsoft/CMake/Ninja/ninja.exe"
New-Item -ItemType Directory -Force runtime/bin, runtime/cuda
Get-ChildItem "$bundle/runtime/bin" -Filter '*.dll' |
    Where-Object Name -NotLike 'atelier_backend_*' | Copy-Item -Destination runtime/bin
& $cmake -S src/backends -B build/msvc-cpu -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DENGINE_DEPENDENCIES=$bundle" -DCMAKE_BUILD_TYPE=Release
& $cmake --build build/msvc-cpu --parallel 4

$cuda = 'C:/Program Files/NVIDIA GPU Computing Toolkit/CUDA/v13.2'
& $cmake -S src/backends -B build/msvc-cuda -G Ninja "-DCMAKE_MAKE_PROGRAM=$ninja" "-DENGINE_DEPENDENCIES=$bundle" "-DENGINE_RUNTIME=$PWD/runtime/cuda" -DENGINE_LLAMA_CUDA=ON "-DENGINE_CUDA_LIB_DIR=$cuda/lib/x64" -DCMAKE_BUILD_TYPE=Release
& $cmake --build build/msvc-cuda --target atelier_backend_llama --parallel 4
Get-ChildItem "$cuda/bin/x64" -Filter '*.dll' |
    Where-Object Name -In 'cublas64_13.dll','cublasLt64_13.dll','cudart64_13.dll' |
    Copy-Item -Destination runtime/cuda

cargo build --locked --offline
cargo test --locked --offline
cargo clippy --locked --offline --all-targets -- -D warnings
./target/debug/atelier-engines-native.exe catalog runtime/bin
./tests/verify-cli.ps1 -Bundle $bundle -Runtime runtime/bin

$env:ATELIER_NATIVE_FIXTURES = $bundle
$env:ATELIER_NATIVE_RUNTIME = (Resolve-Path runtime/bin).Path
cargo test --locked --offline --test real_models -- --ignored --skip cuda_live_placement_and_residency --test-threads=1 --nocapture

$env:ATELIER_NATIVE_RUNTIME = (Resolve-Path runtime/cuda).Path
$env:ATELIER_LLAMA_VERBOSE = '1'
./target/debug/atelier-engines-native.exe hardware runtime/cuda llama
cargo test --locked --offline --test real_models cuda_live_placement_and_residency -- --ignored --nocapture
```

`verify-cli.ps1` 根据真实夹具写出可直接调用的运行清单、原生结果和日志，目录为 `runtime/verification/`。例如 `atelier-engines-native run runtime/bin runtime/verification/llama.cpp.run.json`。清单中的 `model` 选择 `assets` 里同名的 `plan.model_id`。`session` 默认为 false，各次调用的 `delivery` 默认为 `single`。改为 `stream` 后，在 stderr 同步输出原生增量字节及进度。每个调用的 `model_params` 用步骤 ID 指向该步骤的原生请求对象，省略时使用资产自己的默认值或绑定。媒体路径是本地桥接参数。资产可通过 `model_params_schema` 提供各步骤的原生参数说明，`describe RUNTIME ASSET.json` 同时显示资产声明和已加载桥接能力。

## 实测结果

ABI v2 收敛后复跑通过 12 项单元测试、4 项 CPU 真实桥接测试、1 项 CUDA 真实桥接测试及 CLI 六后端验证。`cargo fmt -- --check` 和 Clippy 检查也已通过。

| 入口与模型 | 实测结果 |
| --- | --- |
| CLI CPU，六个后端 | 6/6 后端，19 项真实结果检查。Gemma 3 270M Q8 生成文本，Whisper base.en 转写 JFK，Silero VAD 输出语音段，SDXS 生成 512×512 PNG，MobileSAM 生成掩膜，ONNX Runtime MNIST top-1 为 7。独立测试读取实际 DLL 返回的六份参数与能力描述，核对已支持及未支持的控制项。 |
| Rust CPU，Gemma 和 Whisper | Gemma 的四种交付组合返回一致的有效结果，逐 token 回调拼接后等于终态文本。还验证一次加载跨会话调用复用、发出首个真实 token 后停止、独立线程触发会话失效、回收及未知原生参数拒绝。Whisper 上游实际进度与分段增量均收到，合并文本与终态一致，从进度回调发起的停止得到取消结果。 |
| Rust CPU，完整与分段 MNIST | ONNX 发现识别真实 MNIST 两阶段。features 释放后 classifier 才加载。拆分结果的 10 个 logits 与完整模型逐项相等。停止发生在加载后、推理前时回收句柄。多阶段流式请求返回不支持。 |
| Rust CUDA，Gemma Q8 | 自动单卡与显式双卡 layer 各完成推理，F32 KV cache 和 mmap 参数走实际加载路径。双卡日志显示层 0–9 在 CUDA0、10–18 在 CUDA1。单次显存采样，单位字节，CUDA0 为 16014901248 → 15943598080 → 16004415488，CUDA1 为 16002318336 → 15775825920 → 16002318336，依次为加载前、会话驻留、失效释放后。双卡流式在发出首个结果块后收到停止，返回取消结果。 |

独立验证集中于 Windows。IREE 尚无桥接。GPU 上的 whisper.cpp、audio.cpp、vision.cpp、stable-diffusion.cpp 和 ONNX Execution Providers，Stable Diffusion DGL 多单元、llama.cpp 的 row 分片与其余精度组合均未在本次执行。ONNX Runtime、stable-diffusion.cpp、vision.cpp、audio.cpp 当前没有在途停止和流式交付接口。公共媒体字段和 C4 文件解析、Kernel 注册和生命周期接线、现网迁移均在本阶段之外。
