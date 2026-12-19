# 视频源只读探测

公共处理器为 `engines.probe_source`，使用 Ephemeral 消息。远端传 `data={"source":"https://example.com/video"}`，本地传 `data={"source":{"owner":"调用方域","virtual_path":"inputs/clip.mp4"}}`。远端读取本域 ingest 设置。

成功回执包含 `ok`、`kind`、`source`、`title`、`title_source`、`thumbnail`、`duration` 和 `video.width/height`。远端 `source` 是规范 URL，本地 `source` 是输入 C4 标识。封面不存在时为 null。本地标题无嵌入元数据时使用逻辑文件名。时长单位为秒。

可预期的来源失败：`{ok:false,kind,source,error:{code,message}}`。错误码：INVALID_SOURCE、NOT_FOUND、NOT_FILE、UNREADABLE、INVALID_MEDIA、NOT_VIDEO、NOT_SINGLE_VIDEO、LIVE_SOURCE、AUTH_REQUIRED、UNSUPPORTED_SOURCE、REMOTE_UNAVAILABLE、INCOMPLETE_METADATA。无效载荷、C4 对象解析失败及环境配置故障通过处理器错误返回。

探测使用本域常驻 CPU 工具 worker。取消通过 `engines.cancel`，等待超时后可按同一 message_id 继续等待。活动探测计入 `engines.ping.active_calls`。

本地只读文件与ffprobe元数据；需有非附图的视频流和有限正时长，静态图片、纯音频和损坏文件明确失败。远端通过现有YouTubeIngest采集策略读取yt-dlp元数据，download=False且skip_download=True，不下载媒体/封面或写入infojson；禁用探测缓存，缩短网络重试。拒绝频道、播放列表、直播/预告及无可确认视频格式的来源。仅返回摘要，不返回cookie、签名播放流地址或完整原始元数据。

这是探测时的元数据可访问性确认，不预先下载整段媒体，不能保证稍后下载时平台权限、签名或网络仍然不变。任务正式执行仍需处理真实下载失败。
