Closes #16
Closes #17

## 修复范围
- 引擎会话启动：使会话 worker 使用和普通执行一致的通用运行设置，不另建配置来源。
- 视频采集设置：修正 `cookies_from_browser`、`remote_components` 和 `extractor_args` 的注册类型。

## 验证
- 用临时路径及占位凭据检验会话 worker 的环境传递，不下载模型。
- 验证字段注册及列表/JSON 经设置入口的往返。只改引擎域，不改内核、Web、线上数据或部署。
