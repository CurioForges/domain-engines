# atelier-engines

**Atelier 域:engines** —— 媒体处理与模型调用(media/ 簇 + llm/ 簇);**GPU 重型推理引擎的唯一归属**。

作 **git 子模块**挂进变体的域根:`src/engines`,由 [atelier-core](http://debian.lan:3257/Carnation/atelier-core) 按"目录即路由"发现。**它是被其他域当库依赖的组件**(`from ..engines import …`)——scheduler / platform_adapters / daemons / task 都需要它一起存在。

## 导入约定
- 内核:绝对 `from atelier_core.core import …`
- 自身:相对 `from ..base import …` / `from ..llm.llm_general import …`
- 不引其他域(纯库,无共存依赖;反向:多域依赖它)

## 嵌套子模块
- `media/indextts` → https://github.com/index-tts/index-tts(IndexTTS-2 声纹克隆;`git submodule update --init --recursive` 拉取)

## 权重载入纪律(本地优先 → 本地失败才兜底下载)
**所有引擎的权重载入一律经 `base.load_local_first(load, fetch=None, desc=...)`,不另起炉灶。**

1. `hf_offline()` 下调 `load()`:本地齐全 → 零联网直载(断网/网络抖动不影响);
2. 本地缺/残/坏 → `fetch()` 补齐(非 HF 源:GDrive/NGC/ModelScope/散文件);HF 源可不给 fetch,联网 `load()` 自己缺啥补啥;
3. 联网重载仍败 → 显式抛错,链上本地那次的原因。兜底在 except 块外执行(防失败那次已上卡的半成品占着显存重载 OOM)。

写法要点:
- `load` 须**幂等、返回对象**(不在里面赋 `self.*`)——它可能被调两次;
- pyannote `Model/Pipeline.from_pretrained` 遇仓不可达/gated 未授权会 **print 后返回 None 而不抛**,`load` 里必须判 None 并抛;
- gated 仓的 token 只是**下载**的前置条件,放进 `fetch` 检查,不要挡在本地载入之前;
- 读环境变量做 import 期常量的库(如 paddlex `PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK`)必须在 **import 之前**设。

禁止(均为实测踩过的坑,2026-09-14):
- **运行期设 `os.environ["HF_HUB_OFFLINE"]` 当离线开关**——hub 在 import 时把它求值成模块常量、transformers 再快照一次,库 import 后改 env 什么都不变。离线只能经 `hf_offline()`(改模块属性 + `reset_sessions`)。旧 `load_hf_resilient` 的"失败后强制离线重载"正因此永不生效,已删。
- **先联网、失败再退离线**——hub 断网时每个文件先退避重试 5 次(单引擎白耗 30~110s);transformers 4.52.4 `utils/hub.py` 的断网回落分支 except 的是内置 `ConnectionError`,接不住 hub 抛的 `requests.exceptions.ConnectionError`,分词器类载入断网直接失败;gated 仓在线遇授权错误(非连接错误)也不回落缓存。
- **用"某个文件存在"预判代替载入**——文件在不等于完整/可用;以本地载入是否成功为准。

## 静音 / 停顿检测(`media/pause_detect.py`,全项目唯一实现)
任意音频 → 两路停顿区间(**音节路**给说话 / **乐句路**给音乐及其他声音),区间中点 = 切点;调用方不传参数,算法只有常数、没有阈值。
入口闸门挡物理上无声(数字静音 / 恒定底噪);"在整体里听不见"的分轨残留由手里有原混音的调用方判断。
算法、常数、验证、被否方案与迁移清单见 [docs/pause_detect.md](docs/pause_detect.md)。其它静音判定逐个迁移到此后删除。

## 依赖(重!变体 pyproject 需纳入)
GPU 推理栈:`torch` / `faster-whisper` / `ctranslate2` / `demucs` / `ollama` / `paddleocr` 等(按 CUDA 版本锁死)。挂载(header/schema)本身需 `ollama` 等;引擎实例化才载 torch/权重。具体清单见旧 Architecture pyproject 的重型依赖段。
