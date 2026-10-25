# engines 域与设置

引擎库保持纯计算；设置字段由本域的 EngineSettings 与 IngestConfig 声明。engines 进程启动时把字段描述和旧表中的现存值发送到 web.settings_register。Web 域在自己的 web_settings_catalog / web_settings_values 分类中保存定义和配置值，并在注册响应中返回各设置区的逻辑存储位置。engines 在每次需要配置时通过内核存储枢纽直接读取 Web 域的设置记录；修改仍通过 web.settings_update 由 Web 校验并写入。term_cloud_api_key、采集 Cookie 等密钥只在内核跨域存储查询中供所属域使用，Web HTTP 设置列表只返回是否已配置。

旧 engines_settings 与 engines_ingest_settings 分类仅供首次注册迁移；运行时不再从中读取或写入。采集配置仍由 engines.configure_ingest 校验 IngestConfig，拒绝 Python 回调和不可执行的 Node 路径。
