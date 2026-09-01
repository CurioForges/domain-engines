# atelier-engines

**Atelier 域:engines** —— 媒体处理与模型调用(media/ 簇 + llm/ 簇);**GPU 重型推理引擎的唯一归属**。

作 **git 子模块**挂进变体的域根:`src/engines`,由 [atelier-core](http://debian.lan:3257/Carnation/atelier-core) 按"目录即路由"发现。**它是被其他域当库依赖的组件**(`from ..engines import …`)——scheduler / platform_adapters / daemons / task 都需要它一起存在。

## 导入约定
- 内核:绝对 `from atelier_core.core import …`
- 自身:相对 `from ..base import …` / `from ..llm.llm_general import …`
- 不引其他域(纯库,无共存依赖;反向:多域依赖它)

## 嵌套子模块
- `media/indextts` → https://github.com/index-tts/index-tts(IndexTTS-2 声纹克隆;`git submodule update --init --recursive` 拉取)

## 依赖(重!变体 pyproject 需纳入)
GPU 推理栈:`torch` / `faster-whisper` / `ctranslate2` / `demucs` / `ollama` / `paddleocr` 等(按 CUDA 版本锁死)。挂载(header/schema)本身需 `ollama` 等;引擎实例化才载 torch/权重。具体清单见旧 Architecture pyproject 的重型依赖段。
