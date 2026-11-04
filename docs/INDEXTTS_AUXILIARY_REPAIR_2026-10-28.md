# IndexTTS 2.5 辅助模型完整性修复

截图报错是 `hf_cache/w2v-bert-2.0` 只有配置、README 和缓存元数据，没有实际模型权重。不是路径拼接错误。

原加载器用 `isdir` 判断，下载工具用目录非空判断；半成品目录绕过两个检查。主模型的失败重试只下载 IndexTTS 主仓库，不能修复这个辅助目录。

## 修改

- `indextts/utils/model_download.py` 统一判断配置、预处理配置和非空权重；支持 safetensors、PyTorch 单文件及完整分片索引。旧缓存迁入后仍须检查，缺失继续下载，下载后仍不完整显式报错。
- w2v 下载限定 Transformers 所需配置和 safetensors，避免重复下载另一套 fairseq 权重；文件筛选同时传给 HF / ModelScope。
- `indextts/infer_v2_5.py` 在模型上 GPU 前调用一次辅助准备入口，后续使用返回路径，移除三处各自的目录判断。
- CAMPPlus / BigVGAN 的缺失判断也排除零字节文件。

## 本机验证

- Windows 原生 indextts 独立环境：3 个回归测试通过（半成品和旧缓存修复、缺失/空分片、下载后仍不完整）。
- 实际文件补齐到 `G:\Atelier\atelier-solo\checkpoints\indextts-2.5\hf_cache`：w2v-bert、semantic codec、CAMPPlus、BigVGAN。
- Transformers 使用 `local_files_only=True` 在 CPU 成功加载真实 `Wav2Vec2BertModel`，580493120 参数。日志 `tmp/indextts-aux-repair-filtered.out.log` 中 `W2V_CPU_LOAD_OK`。
- ModelScope 没有 NVIDIA BigVGAN 对应仓库；现有下载器自动转 hf-mirror 并成功完成，没有停在该 404。
- Kernel 宪法检查：560 文件、11 表、0 违规。
- 没有重启用户服务、重试原管线或执行 GPU 合成；本记录不代表整条 IndexTTS 管线已验收。
