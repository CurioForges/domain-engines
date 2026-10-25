# 当前验证状态

替身引擎、替身子环境及其专用验证脚本已删除。历史替身验证不作为真实模型可用性的证明。真实模型验证以 tmp/mounted-weight-probe.json 等实际加载记录为准。

2026-10-19：通过真实内核调用 engines.RifeEngine，读取 /mnt/wsl/checkpoints/rife/flownet.pkl，将 1 秒 320×256 视频插帧成 2 秒；返回 method=rife_interpolate、frames_changed=8。证据：变体 tmp/mounted-weight-probe.json。
