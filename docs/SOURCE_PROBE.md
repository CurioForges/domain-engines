# 视频源只读探测

公共处理器：`engines.probe_source`。输入 `data={"source":"HTTP(S)单视频URL或服务器本地文件路径"}`；建议使用 Ephemeral 消息。不接收客户端 cookie 或运行环境配置，远端读取本域现有 ingest 设置。

成功：`{ok:true,kind:"remote"|"local",source,title,title_source:"metadata"|"filename",thumbnail:string|null,duration:number|null,video:{width:number|null,height:number|null}}`。source 是元数据提供的规范视频地址或解析后的服务器绝对路径。封面不存在返回 null；本地不额外生成封面，标题无嵌入元数据时使用真实文件名。时长单位秒。

可预期的来源失败：`{ok:false,kind,source,error:{code,message}}`。错误码：INVALID_SOURCE、NOT_FOUND、NOT_FILE、UNREADABLE、INVALID_MEDIA、NOT_VIDEO、NOT_SINGLE_VIDEO、LIVE_SOURCE、AUTH_REQUIRED、UNSUPPORTED_SOURCE、REMOTE_UNAVAILABLE、INCOMPLETE_METADATA、TIMEOUT。无效载荷及环境/服务配置故障属于处理器失败，不伪装成来源成功或来源失效。

探测最多并行两个独立CPU工作进程，不占引擎重推理互斥锁。每次执行超时45秒，超时/取消回收工作进程；排队与设置读取可能增加等待时间。客户端以同一message_id持续等待，不能因一次等待超时重复提交。活动探测计入engines.ping.active_calls。

本地只读文件与ffprobe元数据；需有非附图的视频流和有限正时长，静态图片、纯音频和损坏文件明确失败。远端通过现有YouTubeIngest采集策略读取yt-dlp元数据，download=False且skip_download=True，不下载媒体/封面或写入infojson；禁用探测缓存，缩短网络重试。拒绝频道、播放列表、直播/预告及无可确认视频格式的来源。仅返回摘要，不返回cookie、签名播放流地址或完整原始元数据。

这是探测时的元数据可访问性确认，不预先下载整段媒体，不能保证稍后下载时平台权限、签名或网络仍然不变。任务正式执行仍需处理真实下载失败。
