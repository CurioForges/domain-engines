# S10 混流停滞修复

原任务 `6f6b72f4-9665-4f98-8242-37c8d8cb78bd` attempt 17 在 S10 停滞；只读 scheduler.get 回执确认仍 running、93%。FFmpeg 进程存在且持续消耗 CPU，成片文件不再增长。

相同输入及本机 FFmpeg `N-117043-g8707c8660d-20240915` 在临时目录复现：`-c:v copy -af apad -shortest` 在约35秒进度后停滞，12秒验证超时后只终止验证进程。不是 UI 丢失完成进度。

修复唯一入口 `media/ffmpeg_tools.py::FfmpegTools.mux_video_audio`：严格探测视频实际时长，拒绝非正/非有限值，使用有限 `apad=whole_dur=<duration>` 和输出 `-t <duration>`。进度总量不用于决定媒体时长。保持视频复制、AAC、流映射及 faststart。

Windows hf4-media 独立环境验证：

- 通过实际修改后的 FfmpegTools 处理原素材：2.391秒完成；保留1086视频帧，视频36.236200秒，音频36.236009秒。
- 成片验证产物仅在 `tmp/mux-fixed-engine.mp4`，未覆盖任务原成片。
- 2项回归测试通过，覆盖无效时长拒绝启动，以及真实FFmpeg短音频补齐、长音频截断；输出保持视频30帧和1.2秒，子进程超时防止旧实现挂住测试。
- 未停止原任务、重启服务或自动重试管线。旧运行进程已经持有旧命令，源代码变更不会修改它的参数。

证据：`tmp/mux-hang-reproduction.json`、`tmp/mux-fixed-engine-verification.json`、`tmp/mux-media-tests.err.log`、`tmp/mux-current-job.json`。
