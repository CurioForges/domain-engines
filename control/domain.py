"""Native engine domain: SDK handlers execute the existing engine implementations."""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import signal
import threading
import time
from pathlib import Path

from atelier_sdk import AtelierDomain

logger = logging.getLogger(__name__)
from domains.engines.execution.worker_client import WorkerCancelled, WorkerSession
from domains.engines.execution.tool_worker import ToolWorker
from domains.engines.execution.service_worker import SERVICE_ENGINES, ServiceWorker
from domains.engines.execution.cancellation import Cancellation, ExecutionCancelled, execution_slot
from domains.engines.control.catalog import discover
from domains.engines.control import environment_plan
from domains.engines.execution.message_data import EngineData


EngineCancelled = ExecutionCancelled

# 实时进度只留给**没有自己卡片**的阶段:排队、调用工具。
# 其余阶段(preparing_environment / starting_worker / loading / inferring / executing_batch / releasing …)
# 都有生命周期 start/finish 或批量卡承载,再发进度就会变成重复卡片。
_STAGE_PROGRESS_VISIBLE = frozenset({'queued', 'executing_tool'})

# 调用方注入的系统文本上限：它会被拼进 system，不能当成无限缓冲区。
SYSTEM_MAX_CHARS = 8192


def _validate_system(value):
    """校验调用方注入的系统文本；None 表示"未注入"，沿用引擎默认任务。"""
    if value is None:
        return None
    if not isinstance(value, str):
        raise TypeError('system 必须是字符串')
    if len(value) > SYSTEM_MAX_CHARS:
        raise ValueError(f'SYSTEM_TOO_LARGE system 超过 {SYSTEM_MAX_CHARS} 字符')
    return value


class _Session:
    """一个已载入模型的会话:持有 worker 与执行槽位,直到 unload 或来源域下线。"""

    def __init__(self, key, declaration, worker, owner, info, owner_instance=None, system=None,
                 load_call_id=None):
        self.key = key
        self.declaration = declaration
        self.worker = worker
        self.owner = owner
        # 会话属于"来源域的那一代进程"：来源域重启后 instance_id 变化，旧会话必须失效，
        # 否则旧会话会一直占着执行槽位（发布域重启后就是这样泄漏的）。
        self.owner_instance = owner_instance
        # 调用方注入的稳定任务文本；会话内不变，否则会打断引擎的前缀缓存。
        self.system = system
        self.session_id = f'{declaration.handler}:{owner}'
        self.device = (info or {}).get('device')
        self.pid = getattr(worker, 'worker_pid', None)
        self.infers = 0
        self.created_at = time.time()
        self.slot_held = True
        self.lock = threading.Lock()
        self.load_call_id = load_call_id
        self.current_call_id = load_call_id


class EngineDomain:
    def __init__(self, sdk=None, catalog=None):
        self.sdk = sdk or AtelierDomain('engines')
        self.engines = discover() if catalog is None else catalog
        # 环境规划：处理器 → 环境 的映射只来自 catalogue，不 import 任何模型依赖。
        self.handler_environments = environment_plan.handler_environments(self.engines)
        self.environment_requirements = None   # 最近一次管线声明快照（需求真源）
        self.environment_plan = None           # 最近一次只读规划结果
        self.env_progress_log = ''             # 最近一行构建输出（推给 web 当进度文本）
        self.env_progress_payload = None       # 最近一次推给 web 的快照
        self.env_rate = 0                      # 构建速率（字节/秒），磁盘剩余量采样
        self.prewarm_active = False
        self.prewarm_profiles: dict[str, str] = {}  # 环境名 → building/ready/failed
        self.pipeline_revision = 0
        self.execution = asyncio.Lock()
        self.active = {}
        self.prewarm_lock = threading.Lock()
        self.prewarm_state: dict[str, str] = {}
        self.prewarm_queue: list[tuple[str, str, tuple]] = []
        self.prewarm_thread = None
        # 有人明确要过环境（启动器/接口调用过 prewarm）才允许构建；声明迟到时补建，
        # 但不能因为管线声明刚到就替用户下载几个 G。
        self.prewarm_requested = False
        # 暖机：内核启动后后台把重 import 跑一遍，把冷载入成本挪到空闲时段。
        self.warm_lock = threading.Lock()
        self.warm_state: dict[str, str] = {}
        self.warm_thread = None
        self.warm_cancel = threading.Event()
        self.sessions: dict = {}
        self.session_lock = asyncio.Lock()
        # 最近一次 Kernel 域状态快照：用于判断来源域当前代际（instance_id）。
        self.domain_state = None
        self.pipelines_instance = None
        self.loop = None
        self.ready = False
        self.stopping = False
        self.owner_epoch = None
        self.capability_revision = 1
        from domains.engines.base import kernel_logging
        from domains.engines.base.model import BaseModel
        kernel_logging.install(self.sdk)   # 本进程 stdlib 日志 → 内核；子进程走自己的 sink
        BaseModel.sdk = self.sdk           # 模型池/子进程中继线程用它把记录交回内核
        self.capability_publisher = None
        self.settings_locations = {}
        from domains.engines.environments.profiles import PROJECT_ROOT
        self.project_root = PROJECT_ROOT
        self.data = EngineData(self.project_root / 'engine-artifacts')
        for name, fn in [('ping', self.ping), ('catalog', self.catalog),
                         ('consumer_ready', self.consumer_ready),
                         ('prewarm', self.prewarm),
                         ('pipeline_registry_update', self.pipeline_registry_update),
                         ('inspect', self.inspect), ('cancel', self.cancel)]:
            self.sdk.handler(name)(fn)
        for declaration in self.engines.values():
            self.register(declaration)
        self.sdk.handler('FfmpegTool')(self.media_metadata)
        for name in ('extract_audio','detect_pauses','normalize_video','ingest_video','probe_media','split_support','mux_media',
                     'term_capabilities','translate_terms','probe_llm','language_name','voice_ref_metrics','extract_audio_segment',
                     'score_audio_span','concat_audio','fit_audio_duration','mix_stems','measure_loudness'):
            self.sdk.handler(name)(getattr(self,name))
        for name in ('retime_video_batch','extract_video_slice','concat_videos','compress_videos'):
            self.sdk.handler(name)(getattr(self,name))
        self.sdk.handler('image_tool')(self.image_tool)
        self.sdk.handler('configure_ingest')(self.configure_ingest)
        self.ingest_config_lock = asyncio.Lock()
        self.tool_worker = ToolWorker(
            'hf4-media',
            log=lambda message: self.sdk.logger.info(message, layer='ENGINES', component='ToolWorker'))
        self.service_worker = ServiceWorker(
            'hf4-media',
            log=lambda message: self.sdk.logger.info(message, layer='ENGINES', component='ServiceWorker'))
        self.sdk.handler('probe_source')(self.probe_source)

    async def probe_source(self, msg):
        """只读探测单个视频来源。data={source:string}；返回ok/kind/source/title/thumbnail/duration/video或error，不下载媒体。"""
        if not self.ready or self.stopping:
            raise RuntimeError('引擎域未就绪或正在关闭')
        source = msg.data.get('source')
        if not isinstance(source, str) or not source.strip() or len(source) > 8192 or '\x00' in source:
            raise ValueError('source 必须是非空视频URL或服务器本地路径（最多8192字符）')
        source = source.strip()
        # 独立 CPU 元数据 worker 池：不与模型执行锁互斥，也不限制并发。
        config = await self.settings('ingest') if source.lower().startswith(('http://', 'https://')) else {}
        runtime_settings = await self.settings('general')
        cancelled = Cancellation()
        entry = {'source': msg.source_domain, 'cancel': cancelled,
                 'log_state': {'component': 'SourceProbe'}}
        call_id = msg.message_id
        if call_id in self.active:
            raise ValueError('探测消息已在执行')
        self.active[call_id] = entry

        def run():
            return self.tool_worker.call(
                runtime_settings, cancelled.is_set,
                lambda event: None, call_id, 'source_probe', 'probe_source',
                {'source': source, 'config': config}, None)

        work = asyncio.create_task(asyncio.to_thread(run))
        try:
            return await asyncio.shield(work)   # 不设墙钟；取消走 engines.cancel
        except WorkerCancelled:
            return {'ok': False, 'kind': 'remote' if config or source.startswith(('http://', 'https://')) else 'local',
                    'source': source, 'error': {'code': 'CANCELLED', 'message': '视频来源探测已取消'}}
        finally:
            cancelled.set()
            try:
                try:
                    await asyncio.shield(work)
                except Exception:
                    pass
            finally:
                self.active.pop(call_id, None)

    async def configure_ingest(self,msg):
        """合并本域采集设置，经 Web 域统一校验和保存；不返回 cookie 内容。"""
        from domains.engines.config.ingest_config import IngestConfig
        incoming=msg.data['settings']
        if not isinstance(incoming,dict):raise ValueError('settings 必须为对象')
        if 'cookie_refresher' in incoming:raise ValueError('JSON 设置不接受 Python 回调')
        settings={**(await self.settings('ingest')),**incoming}
        config=IngestConfig(**settings)
        if config.js_runtime_node and not (Path(config.js_runtime_node).is_file() and os.access(config.js_runtime_node,os.X_OK)):
            raise ValueError('js_runtime_node 不是可执行文件')
        response=await self.sdk.request('web.settings_update','Durable',data={'section_id':'ingest','patch':incoming})
        return {'configured_fields':sorted(settings),'updated':response['data'].get('updated',True)}

    async def image_tool(self,msg):
        """图像转换、视频截帧、居中裁切、白底 JPEG 导出。kwargs: operation/source/output/seek/width/height；返回 path。"""
        return await self._audio_tool(msg,'image_tool',module='image_ops')

    async def retime_video_batch(self,msg):
        """批量视频变速及精确帧数编码。kwargs: segments 数组，各含 source/output/span/speed/fps/frames/index；返回 path 数组。"""
        return await self._audio_tool(msg,'retime_video_batch',module='video_ops')

    async def compress_videos(self,msg):
        """通用 HEVC 压缩批次。kwargs: items 数组(source/output/progress_key)；返回逐项 ok/path/error。"""
        return await self._audio_tool(msg,'compress_videos',module='video_ops')

    async def extract_video_slice(self,msg):
        """截取无声视频。kwargs: source、output、span、reencode；返回 path。"""
        return await self._audio_tool(msg,'extract_video_slice',module='video_ops')

    async def concat_videos(self,msg):
        """无损拼接 CFR 视频。kwargs: concat_list_path、output_path、progress_key、progress_total；返回 path。"""
        return await self._audio_tool(msg,'concat_videos',module='video_ops')

    async def _audio_tool(self,msg,operation,kwargs=None,module='audio_ops',*,runtime_settings=None):
        if not self.ready or self.stopping:raise RuntimeError('引擎域未就绪或正在关闭')
        call_id=msg.data.get('call_id') or msg.message_id
        if call_id in self.active:raise ValueError('调用已在排队或执行')
        entry={'source':msg.source_domain,'cancel':Cancellation(), 'log_state': {'component': operation}}
        entry.update(message_id=msg.message_id, logical_id=getattr(msg, 'logical_id', None))
        self.active[call_id]=entry
        status = 'failed'
        try:
            await self._execution_stage(call_id, {'stage': 'queued', 'stage_at': time.time()})
            if entry['cancel'].is_set():raise EngineCancelled('调用已取消')
            if runtime_settings is None:
                runtime_settings = await self.settings('general')
            from domains.engines.base import c4_media
            call_kwargs = dict(msg.data.get('kwargs', {}) if kwargs is None else kwargs)
            c4_outputs = {}
            if c4_media.has_ref(call_kwargs):
                call_kwargs, c4_outputs = await self._c4_prepare(operation, call_kwargs)
            loop = asyncio.get_running_loop()
            def run():
                return self.tool_worker.call(
                    runtime_settings, entry['cancel'].is_set, self._worker_events(call_id, loop),
                    call_id, module, operation, call_kwargs,
                    str(self.project_root / 'pipelines-artifacts')
                        if msg.source_domain == 'pipelines' else str(self.data.root))
            output = await self._run_worker(run, entry)
            if c4_outputs:
                output = await self._c4_finalize(output, c4_outputs)
            status = 'succeeded'
            return output
        except BaseException as exc:
            # 工具调用原来不记异常：内核只回 execution_failed，看不到抛的是什么，
            # 现场（S07 收尾探测）查过一次才知道有多盲。这里把类型/消息/栈打进日志。
            import traceback
            detail = traceback.format_exc()
            self.sdk.logger.error(
                (f'工具调用失败 {operation}: {type(exc).__name__}: {exc}\n{detail[-1800:]}'),
                component=operation, layer='ENGINES')
            raise
        finally:
            try:
                await self._execution_stage(call_id, {'stage': 'cancelled' if entry['cancel'].is_set() else status,
                                                       'stage_at': time.time()})
            finally:
                self.active.pop(call_id,None)

    # ── C4 文件对象桥（B2）───────────────────────────────────────────────
    _C4_INPUT_KEYS = ('input_path', 'path', 'source', 'video_path', 'image_path',
                      'audio', 'audio_path', 'source_audio', 'concat_list_path', 'input_data',
                      'image', 'mixture', 'video', 'wav', 'audio_file',
                      'reference_audio', 'emotion_audio')
    _C4_OUTPUT_KEYS = ('output_path', 'output')
    _C4_REF_OUTPUT_OPS = {'extract_audio', 'extract_audio_segment', 'concat_audio', 'mix_stems',
                         'fit_audio_duration', 'normalize_video', 'extract_video_slice',
                         'concat_videos', 'mux_media', 'retime_video_batch', 'compress_videos',
                         'DemucsEngine', 'image_tool', 'RifeEngine', 'TextEraseEngine',
                         'IndexTTSEngine', 'SpeechSeparationEngine', 'ImageGenEngine', 'SlideEngine',
                         'ingest_video'}

    async def _c4_prepare(self, operation, kwargs):
        """把 kwargs 里的文件引用解析成原生路径；输出引用先建对象并给显式格式。"""
        from domains.engines.base import c4_media
        clean = dict(kwargs)
        outputs = {}
        for key in self._C4_INPUT_KEYS:
            if c4_media.is_ref(clean.get(key)):
                clean[key] = (await c4_media.resolve_input(self.sdk, clean[key])).physical_path
        for key in ('chunks', 'stems', 'audio', 'images'):
            value = clean.get(key)
            if isinstance(value, (list, tuple)) and any(c4_media.is_ref(x) for x in value):
                clean[key] = [(await c4_media.resolve_input(self.sdk, x)).physical_path for x in value]
        for key in self._C4_OUTPUT_KEYS:
            value = clean.get(key)
            if not c4_media.is_ref(value):
                continue
            resolved = await self._c4_output(operation, value)
            clean[key] = resolved.physical_path
            if resolved.format:
                clean.setdefault('output_format', resolved.format)
            outputs[resolved.physical_path] = resolved
        outputs_map = clean.get('outputs')
        if isinstance(outputs_map, dict):
            resolved_outputs = {}
            formats = {}
            for name, ref in outputs_map.items():
                if not c4_media.is_ref(ref):
                    resolved_outputs[name] = ref
                    continue
                resolved = await self._c4_output(operation, ref)
                resolved_outputs[name] = resolved.physical_path
                if resolved.format:
                    formats[name] = resolved.format
                outputs[resolved.physical_path] = resolved
            if formats:
                if len(set(formats.values())) == 1:
                    clean.setdefault('output_format', next(iter(formats.values())))
                else:
                    clean.setdefault('output_formats', formats)
            clean['outputs'] = resolved_outputs
        output_paths = clean.get('output_paths')
        if isinstance(output_paths, (list, tuple)) and any(c4_media.is_ref(x) for x in output_paths):
            resolved_list = []
            for ref in output_paths:
                if not c4_media.is_ref(ref):
                    resolved_list.append(ref)
                    continue
                resolved = await self._c4_output(operation, ref)
                resolved_list.append(resolved.physical_path)
                outputs[resolved.physical_path] = resolved
                if resolved.format:
                    clean.setdefault('output_format', resolved.format)
            clean['output_paths'] = resolved_list
        for key in ('segments', 'items'):
            value = clean.get(key)
            if not isinstance(value, list):
                continue
            items = []
            for item in value:
                if not isinstance(item, dict):
                    items.append(item)
                    continue
                item = dict(item)
                if c4_media.is_ref(item.get('source')):
                    item['source'] = (await c4_media.resolve_input(self.sdk, item['source'])).physical_path
                if c4_media.is_ref(item.get('output')):
                    resolved = await self._c4_output(operation, item['output'])
                    item['output'] = resolved.physical_path
                    if resolved.format:
                        item['output_format'] = resolved.format
                    outputs[resolved.physical_path] = resolved
                items.append(item)
            clean[key] = items

        async def walk(value):
            # 兜底：任何残留的文件对象引用都当作输入解析（输出引用上面已换成物理路径）
            if c4_media.is_ref(value):
                return (await c4_media.resolve_input(self.sdk, value)).physical_path
            if isinstance(value, dict):
                return {key: await walk(item) for key, item in value.items()}
            if isinstance(value, list):
                return [await walk(item) for item in value]
            if isinstance(value, tuple):
                return tuple([await walk(item) for item in value])
            return value

        clean = await walk(clean)
        return clean, outputs

    async def _c4_output(self, operation, ref):
        from domains.engines.base import c4_media
        if operation not in self._C4_REF_OUTPUT_OPS:
            raise ValueError(f'{operation} 尚未接入 C4 输出引用（先传原生路径）')
        return await c4_media.create_output(self.sdk, ref['owner'], ref['virtual_path'])

    async def _c4_finalize(self, output, outputs):
        """工具写完后刷新对象元数据，把结果里的原生路径换成文件对象。"""
        from domains.engines.base import c4_media
        if not outputs:
            return output
        mapping = {}
        for physical, resolved in outputs.items():
            mapping[physical] = await c4_media.finish_output(self.sdk, resolved)

        def walk(value):
            if isinstance(value, str):
                return mapping.get(value, value)
            if isinstance(value, dict):
                return {item_key: walk(item_value) for item_key, item_value in value.items()}
            if isinstance(value, list):
                return [walk(item) for item in value]
            if isinstance(value, tuple):
                return tuple(walk(item) for item in value)
            return value

        return walk(output)

    async def extract_audio(self,msg):
        """提取真实 PCM 音轨。data.kwargs: {input_path, output_path}；返回 {path}。"""
        return await self._audio_tool(msg,'extract_audio')

    async def detect_pauses(self,msg):
        """按原停顿算法分析音频。data.kwargs: {path}；返回 {syllable, phrase, cores} 秒区间。"""
        return await self._audio_tool(msg,'detect_pauses')

    async def voice_ref_metrics(self,msg):
        """通用声线参考音质和语速分析。kwargs: audio 数组引用、sampling_rate；返回 components 与 n_syllables。"""
        return await self._audio_tool(msg,'voice_ref_metrics')

    async def extract_audio_segment(self,msg):
        """截取通用音频片段并可选降噪。kwargs: source、output、span 秒区间、denoise。返回 path。"""
        return await self._audio_tool(msg,'extract_audio_segment')

    async def score_audio_span(self,msg):
        """通用声线参考质量评分。kwargs: audio_path、start_sec、dur_sec；返回 0..1 评分。"""
        return await self._audio_tool(msg,'score_audio_span')

    async def concat_audio(self,msg):
        """拼接多个音频文件，复用原媒体工具。kwargs: chunks 路径数组、output_path；返回 path。"""
        return await self._audio_tool(msg,'concat_audio')

    async def normalize_video(self,msg):
        """归一化视频到 SDR/8bit，已满足则不转码。kwargs: input_path、output_path；返回 path。"""
        return await self._audio_tool(msg,'normalize_video')

    async def fit_audio_duration(self,msg):
        """保音高拉伸到目标秒数。kwargs: source、output、target_dur；返回 path。"""
        return await self._audio_tool(msg,'fit_audio_duration')

    async def mix_stems(self,msg):
        """混合音频分轨。kwargs: stems 路径数组、output；返回 path。"""
        return await self._audio_tool(msg,'mix_stems')

    async def measure_loudness(self,msg):
        """测量音频集成响度。kwargs: path；返回 LUFS 数值。"""
        return await self._audio_tool(msg,'measure_loudness')

    async def split_support(self,msg):
        """检查指定语种是否具备原句法模型，不载入权重。kwargs: lang；返回 supported。"""
        return await self._audio_tool(msg, 'split_support', module='worker_tools')

    async def probe_media(self,msg):
        """读取媒体时长和视频流元数据。kwargs: path；返回 duration、video_stream。"""
        return await self._audio_tool(msg,'probe_media')

    async def mux_media(self,msg):
        """合流视频与音频，复用原 FFmpeg 实现并补齐音频尾部。kwargs: video_path、audio_path、output_path、progress_key、progress_total。"""
        return await self._audio_tool(msg,'mux_media')

    async def settings(self,section_id):
        registration=getattr(self,'settings_registration',None)
        if registration is not None:
            result=await registration
            self.settings_locations.update(result.get('locations',{}))
        location=self.settings_locations.get(section_id)
        if not location:raise RuntimeError(f'Web 未返回 {section_id} 设置的存储位置')
        result=await self.sdk.storage_query(domain=location['domain'],category=location['category'],
                                                  record_id=location['record_id'],limit=1)
        if len(result['items']) != 1:raise RuntimeError(f'Web 设置记录不存在: {section_id}')
        return result['items'][0]['data']

    async def llm_settings(self):
        settings = await self.settings('general')
        return {key: value for key, value in settings.items()
                if key not in ('huggingface_token', 'models_dir', 'ollama_token')}

    async def language_name(self,msg):
        """语言码转翻译引擎使用的语言名。kwargs: code；返回字符串，不加载模型。"""
        return await self._audio_tool(msg,'language_name',module='llm_ops')

    async def probe_llm(self, msg):
        """探测未保存的 LLM 表单配置。Ephemeral data: {host, token, model, capability?: chat|embedding, mode?: inference|models}。不读取已保存 LLM 配置，不回显 Token。默认一次最小推理；models 仅查询模型列表。"""
        from domains.engines.config.llm_probe import validate_probe
        params = validate_probe(msg.data)
        return await self._audio_tool(msg, 'probe_llm', params, module='llm_ops', runtime_settings={})

    async def term_capabilities(self,msg):
        """返回云端术语是否配置完整；不返回端点凭据。"""
        settings=await self.llm_settings()
        return {'enabled':all(settings.get(k) for k in ('term_cloud_base_url','term_cloud_model','term_cloud_api_key'))}

    async def translate_terms(self,msg):
        """通过现有云端术语引擎翻译候选。kwargs: items、target_language；返回各术语译名、置信度与判定。"""
        kwargs=dict(msg.data.get('kwargs',{}))
        if 'settings' in kwargs:raise ValueError('术语配置由引擎域所有')
        kwargs['settings']=await self.llm_settings()
        return await self._audio_tool(msg,'translate_terms',kwargs,module='llm_ops')

    async def ingest_video(self,msg):
        """yt-dlp 采集视频、封面和元数据。kwargs: url、output_dir。配置由 Web 域统一保存。"""
        kwargs=dict(msg.data.get('kwargs',{}))
        if 'config' in kwargs:raise ValueError('采集配置由引擎域管理')
        kwargs['config']=await self.settings('ingest')
        return await self._audio_tool(msg,'ingest_video',kwargs)

    async def media_metadata(self,msg):
        """读取视频宽高，复用本域原 FfmpegTool；与模型调用共享串行执行锁。data: {path: 视频路径}。"""
        return await self._audio_tool(msg, 'media_metadata', {'path': msg.data['path']}, module='worker_tools')

    async def _run_worker(self, run, entry):
        """Keep ownership until the synchronous Worker and its process tree stop."""
        work = asyncio.create_task(asyncio.to_thread(run))
        try:
            output = await asyncio.shield(work)
        except asyncio.CancelledError:
            entry['cancel'].set()
            while not work.done():
                try:
                    await asyncio.shield(work)
                except asyncio.CancelledError:
                    continue
                except Exception:
                    break
            if not work.cancelled():
                work.exception()
            raise
        if entry['cancel'].is_set():
            raise EngineCancelled('引擎调用已取消')
        return output

    def _worker_event(self, event):
        if event['event'] == 'log':
            record = event['record']
            from domains.engines.base import kernel_logging
            if record.get('ephemeral'):
                method, message, fields = kernel_logging.normalize(record)
                fields['ephemeral'] = True
                getattr(self.sdk.logger, 'info')(message, **fields)
            else:
                kernel_logging.emit(self.sdk, record)

    def _emit_call_progress(self, call_id, component, total, done, *,
                            state=None, waiting=False, message=None):
        """主进程统一发引擎调用进度卡（key=call:<call_id>，含总数/完成数/终态）。"""
        total = max(1, int(total or 1))
        done = max(0, min(total, int(done or 0)))
        fields = {'ephemeral': True, 'key': f'call:{call_id}', 'frac': done / total,
                  'waiting': bool(waiting)}
        if state:
            fields['state'] = state
            if state == 'completed':
                fields['done'] = True
        self.sdk.logger.info(message or f'{component} {done}/{total} 项',
                             component=component, layer='ENGINES', **fields)

    def _log_call_end(self, state, message, component, call_id, record):
        """调用收口行:失败走 error 级并带上原因——否则日志面板只有"失败"两字,得再去翻调用记录。"""
        if state == 'fail':
            reason = str(record.get('error') or '').strip().splitlines()
            if reason and reason[0].strip():
                message = f'{message}，error={reason[0].strip()[:200]}'
            self.sdk.logger.error(message, component=component, layer='ENGINES', phase=f'call:{state}:{call_id}')
        else:
            self.sdk.logger.info(message, component=component, layer='ENGINES', phase=f'call:{state}:{call_id}')

    async def _execution_stage(self, call_id, event, record=None):
        entry = self.active[call_id]
        state = {key: event[key] for key in ('stage', 'stage_at', 'worker_pid', 'profile', 'operation') if key in event}
        state.update(call_id=call_id, message_id=entry.get('message_id'), logical_id=entry.get('logical_id'))
        if record is not None:
            state.update(message_id=record['message_id'], logical_id=record['logical_id'])
            # Keep the owning Worker PID distinct from nested vision/language Workers.
            if 'worker_pid' in state:
                state['stage_worker_pid'] = state.pop('worker_pid')
            record.update(state)
            await self.save(call_id, record)
        entry.setdefault('log_state', {}).update(state)
        component = entry['log_state'].get('component') or 'Worker'
        stage = state['stage']
        terminal = stage in ('succeeded', 'failed', 'cancelled')
        # 一次调用只有一条实时进度行,key 统一为 call:<call_id>;阶段只写文案,不另开卡片。
        log_state = entry['log_state']
        if record is not None:
            total = max(1, int(record.get('batch_size') or 1))
            done = int(record.get('completed_items') or 0)
            if terminal:
                done = total if stage == 'succeeded' else min(done, total)
                state_name = {'succeeded': 'completed', 'failed': 'failed', 'cancelled': 'cancelled'}[stage]
                started = record.get('started_at') or record.get('queued_at')
                elapsed = max(0.0, time.time() - started) if started else 0.0
                self._emit_call_progress(call_id, component, total, done, state=state_name,
                                         message=f'{component} {done}/{total} 项，耗时 {elapsed:.2f} 秒')
                log_state.pop('progress_open', None)
            elif stage in _STAGE_PROGRESS_VISIBLE:
                log_state['progress_open'] = True
                self._emit_call_progress(call_id, component, total, done,
                                         waiting=stage in ('queued', 'loading'),
                                         message=f'{component} {done}/{total} 项')
        elif terminal or stage not in _STAGE_PROGRESS_VISIBLE:
            if log_state.pop('progress_open', False):
                self.sdk.logger.info('', ephemeral=True, key=f'call:{call_id}',
                                     waiting=False, done=True, component=component)
        else:
            log_state['progress_open'] = True
            self.sdk.logger.info(f'引擎执行阶段 {stage}', ephemeral=True, key=f'call:{call_id}',
                                 waiting=True, component=component)
        # Best-effort observation; durable invocation records own the authoritative snapshot.
        try:
            self.sdk.logger.debug(f'引擎执行阶段 {stage}', console_only=True, component='Worker',
                                  call_id=call_id, stage=stage)
        except Exception as error:
            self.sdk.logger.warn(f'执行阶段观察发送失败 type={type(error).__name__}', component='Worker')

    def _worker_events(self, call_id, loop, record=None, on_progress=None):
        def event(message):
            if message['event'] == 'stage':
                asyncio.run_coroutine_threadsafe(self._execution_stage(call_id, message, record), loop).result()
            elif message['event'] == 'progress' and on_progress is not None:
                on_progress(message['done'], message['total'])
            elif message['event'] == 'log':
                from domains.engines.base import kernel_logging
                log_record = dict(message['record'])
                log_record['phase'] = kernel_logging.canonical_phase(log_record.get('phase'), call_id)
                self._worker_event({'event': 'log', 'record': log_record})
            else:
                self._worker_event(message)
        return event

    def register(self, declaration):
        async def invoke(msg):
            return await self.invoke(declaration, msg)
        invoke.__doc__ = declaration.description
        self.sdk.handler(declaration.handler)(invoke)

    def ping(self, msg):
        """Engine domain readiness and execution policy, not model readiness."""
        return {'ready': self.ready, 'domain': 'engines', 'language': 'python', 'base': 'BaseModel',
                'engine_count': len(self.engines), 'inference_concurrency': 1,
                'owner_epoch': self.owner_epoch, 'revision': self.capability_revision,
                'pipeline_revision': self.pipeline_revision,
                'environment_plan': (self.environment_plan.as_dict(pipelines=False)
                                     if self.environment_plan is not None else None),
                'active_calls': len(self.active), 'checked_at': time.time(),
                'execution_slot_held': self.execution.locked(),
                'sessions': [{'engine': s.declaration.handler, 'owner': s.owner, 'owner_instance': s.owner_instance,
                              'session_id': s.session_id, 'device': s.device, 'pid': s.pid, 'infers': s.infers}
                             for s in list(self.sessions.values())],
                'executions': [{**entry.get('log_state', {}), 'call_id': call_id}
                               for call_id, entry in list(self.active.items())]}

    async def _runtime_epoch(self):
        info = (await self.sdk.query_runtime(domain='engines')).get('domain')
        if not info or info.get('status') != 'Active':
            raise RuntimeError('Kernel Runtime 未确认 engines 域 Active')
        instance_id = info.get('instance_id')
        if not isinstance(instance_id, int) or instance_id < 1:
            raise RuntimeError('Kernel Runtime 未返回有效 engines instance_id')
        return str(instance_id)

    def _capability_snapshot(self):
        # Read the existing engine-owned static mapping; this does not instantiate or load a model.
        from domains.engines.control.capabilities import TRANSLATION_LANGUAGES
        return {
            'owner_epoch': self.owner_epoch,
            'revision': self.capability_revision,
            'capabilities': {
                'translation_target_languages': sorted(TRANSLATION_LANGUAGES),
            },
        }

    async def _send_capabilities(self):
        if not self.ready or not self.owner_epoch:
            raise RuntimeError('engines 尚未完成能力快照初始化')
        # 存在性只看内核元数据：管线域没在运行时不发业务消息（不产生 target_invalid）。
        owner = (await self.sdk.query_runtime(domain='pipelines')).get('domain')
        if not owner or owner.get('status') != 'Active':
            return {'skipped': 'pipelines_not_running'}
        return (await self.sdk.request(
            'pipelines.engine_capability_snapshot', 'Durable',
            data=self._capability_snapshot(), timeout=10,
        ))['data']

    async def consumer_ready(self, msg):
        """请求本引擎实例向能力消费者重新发送完整快照。"""
        consumer_epoch = msg.data.get('consumer_epoch')
        if not isinstance(consumer_epoch, str) or not consumer_epoch.isdigit():
            raise ValueError('consumer_epoch 必须是 Runtime instance_id 字符串')
        return await self._send_capabilities()

    async def _publish_capabilities_on_start(self):
        last_error = None
        for attempt in range(20):
            try:
                await self._send_capabilities()
                return
            except asyncio.CancelledError:
                raise
            except Exception as error:
                last_error = error
                if attempt < 19:
                    await asyncio.sleep(0.5)
        self.sdk.logger.warn(f'Pipeline 能力快照启动推送失败: {last_error}',
                             layer='ENGINES', component='Capabilities')

    def catalog(self, msg):
        """查询引擎处理器地址与源码文档注释；介绍原样传递，不在注册时拼接接口文本。"""
        return {'engines': [item.public() for item in self.engines.values()], 'inference_concurrency': 1}

    async def records(self, **filters):
        data = await self.sdk.storage_query(category='engines_invocations', limit=2000, **filters)
        if len(data['items']) >= 2000:
            raise RuntimeError('调用审计查询超过当前窗口，请缩小查询范围')
        return [item['data'] for item in data['items']]

    def _slot_snapshot(self):
        """当前独占执行槽快照；不读存储，也不占推理锁。"""
        executions = []
        running = queued = 0
        for call_id, entry in list(self.active.items()):
            state = {'call_id': call_id, 'engine': entry.get('engine')}
            state.update(entry.get('log_state') or {})
            status = entry.get('status', 'queued')
            state['status'] = status
            executions.append(state)
            if status == 'running':
                running += 1
            elif status == 'queued':
                queued += 1
        return {
            'slot': {
                'state': 'busy' if executions else 'idle',
                'active': len(executions),
                'running': running,
                'queued': queued,
                'inference_concurrency': 1,
            },
            'executions': executions,
        }

    async def inspect(self, msg):
        """查询执行槽与调用审计。

        无参数：返回当前独占槽实时状态（idle/busy、running、queued、executions），不占推理锁。
        job_id：返回该任务的调用审计。
        log_state=true：返回调用审计元数据 + 当前槽快照，不返回推理载荷。
        """
        data = msg.data or {}
        if data.get('log_state') is True:
            keys=('call_id','message_id','logical_id','engine','status','batch_size','started_at','finished_at',
                  'domain_pid','worker_pid','completed_items','stage','stage_at','stage_worker_pid','profile','operation')
            result = {'invocations': [{key: value for key,value in record.items() if key in keys}
                                      for record in await self.records()]}
            result.update(self._slot_snapshot())
            return result
        if 'job_id' in data:
            return {'invocations': await self.records(filter={'job_id': data['job_id']})}
        return self._slot_snapshot()

    def _plan_log(self, level, text):
        try:
            getattr(self.sdk.logger, level)(text, layer='ENGINES',
                                            component='EnvironmentPlan', phase='env')
        except Exception:
            pass

    def environment_plan_snapshot(self, *, log=False, reason=None):
        """只读规划：按最近一次管线声明算出需要哪些环境，不改任何构建状态。"""
        from domains.engines.environments.profiles import EXECUTION_PROFILES
        result = environment_plan.plan(
            self.environment_requirements, self.handler_environments,
            EXECUTION_PROFILES, ready=environment_plan.built())
        self.environment_plan = result
        if log:
            self._plan_log('info', f'{result.summary()}（触发：{reason or "未知"}）')
        return result

    def environment_progress(self):
        """当前环境供给快照：web 域 /api/environments 直接转给界面。"""
        plan = self.environment_plan
        needed = list(plan.needed) if plan is not None else []
        missing = list(plan.missing) if plan is not None else []
        states = dict(self.prewarm_profiles)
        failed = [name for name in needed if states.get(name) == 'failed']
        building = [name for name in needed if states.get(name) == 'building']
        if failed:
            stage = 'failed'
        elif missing:
            stage = 'building' if building else 'pending'
        else:
            stage = 'done' if needed else 'idle'
        return {
            'needed': needed,
            'ready': len([name for name in needed if name not in missing]),
            'total': len(needed),
            'missing': missing,
            'current': (building or missing or [None])[0],
            'stage': stage,
            'failed': failed,
            'skipped': list(plan.skipped) if plan is not None else [],
            'mode': environment_plan.mode(),
            'rate': int(self.env_rate),
            'log': self.env_progress_log,
            'updated_at': time.time(),
        }

    def _sample_env_rate(self):
        """构建期间采样安装盘剩余量换算写入速率；一次 syscall，绝不扫缓存目录。

        uv 缓存是几万个文件，量体积在机械盘上要几十秒——那正是旧实现把界面卡住的原因。
        """
        import shutil
        from domains.engines.environments.profiles import ROOT

        def free():
            try:
                return shutil.disk_usage(ROOT / '.venvs').free
            except OSError:
                return None

        before, at = free(), time.time()
        while self.prewarm_active:
            for _ in range(5):
                if not self.prewarm_active:
                    return
                time.sleep(1)
            now = free()
            moment = time.time()
            if now is not None and before is not None and moment > at:
                delta = before - now
                self.env_rate = int(delta / (moment - at)) if delta > 0 else 0
            before, at = now, moment
            self._notify_env_progress()

    def _notify_env_progress(self):
        """状态变化时把快照推给 web；线程里调用，调度到事件循环执行。"""
        loop = getattr(self, 'loop', None)
        if loop is None or loop.is_closed():
            return
        try:
            loop.call_soon_threadsafe(
                lambda: asyncio.ensure_future(self._publish_env_progress()))
        except RuntimeError:
            pass

    async def _publish_env_progress(self):
        payload = self.environment_progress()
        self.env_progress_payload = payload
        try:
            info = (await self.sdk.query_runtime(domain='web')).get('domain')
            if not info or info.get('status') != 'Active':
                return {'skipped': 'web_not_running'}
            return (await self.sdk.request(
                'web.env_progress', 'Durable', data=payload, timeout=10))['data']
        except Exception as error:  # noqa: BLE001 - 进度推送失败不能影响构建
            self.sdk.logger.debug(f'环境进度推送失败: {error}',
                                  layer='ENGINES', component='EnvironmentPlan')
            return None

    def pipeline_registry_update(self, msg):
        """接收管线域推送的 Durable 声明快照，记录本域需要哪些环境。

        需求只保存不执行：管线声明是"要建哪些环境"的真源，与引擎处理器当前是否
        已就绪无关，否则会死锁（没环境→没处理器→管线被过滤→需求为空→不建环境）。
        """
        data = msg.data
        if not isinstance(data, dict):
            raise ValueError('管线声明快照必须为对象')
        revision = data.get('revision')
        if not isinstance(revision, int) or isinstance(revision, bool) or revision < 1:
            raise ValueError('管线声明 revision 必须为正整数')
        pipelines = data.get('pipelines')
        if not isinstance(pipelines, list) or not all(
                isinstance(item, dict) and isinstance(item.get('id'), str) for item in pipelines):
            raise ValueError('pipelines 必须是含 id 的完整声明数组')
        self.environment_requirements = data
        self.pipeline_revision = revision
        result = self.environment_plan_snapshot(log=True, reason='pipeline_registry_update')
        # 声明比预热请求晚到（域启动顺序不固定）：补建缺的，不能让用户卡在"没环境"。
        if (self.prewarm_requested and result.missing
                and environment_plan.mode() == environment_plan.MODE_AUTO):
            started = self._queue_prewarm([(name, name) for name in result.missing], result)
            self._plan_log('info', f'[PREWARM] 声明晚到，补排 {started} 个：{list(result.missing)}')
        self._notify_env_progress()
        return {'accepted': True, 'environment_plan': result.as_dict(pipelines=False)}

    def _prewarm_log(self, level, text, env=None):
        try:
            fields = {'layer': 'ENGINES', 'component': 'Prewarm', 'phase': 'env'}
            if env is not None:
                fields['env'] = env
            getattr(self.sdk.logger, level)(text, **fields)
        except Exception:
            pass

    def _warm_log(self, level, text, env=None):
        try:
            fields = {'layer': 'ENGINES', 'component': 'Warmup', 'phase': 'warm'}
            if env is not None:
                fields['env'] = env
            getattr(self.sdk.logger, level)(text, **fields)
        except Exception:
            pass

    def _warm_one(self, profile):
        """温暖一个环境：子进程 import 既定模块，只为了让页缓存/杀软扫描先付一次钱。"""
        from domains.engines.environments import warm
        with self.warm_lock:
            if self.warm_state.get(profile) in ('warming', 'ready'):
                return
            self.warm_state[profile] = 'warming'
        modules = ', '.join(warm.WARM_IMPORTS.get(profile, ())) or '无'
        self._warm_log('info', f'[WARM] {profile} warming: {modules}', env=profile)
        try:
            result = warm.warm_profile(profile, cancelled=self.warm_cancel.is_set)
        except BaseException as error:  # noqa: BLE001  暖机是尽力而为，不能影响域本身
            with self.warm_lock:
                self.warm_state[profile] = 'failed'
            self._warm_log('warn', f'[WARM] {profile} failed: {error}', env=profile)
            return
        status = result.get('status')
        with self.warm_lock:
            self.warm_state[profile] = 'ready' if status == 'ready' else status
        if status == 'ready':
            self._warm_log('info', f"[WARM] {profile} ready {result.get('elapsed', 0):.1f} 秒（{warm.describe(result)}）", env=profile)
        elif status == 'unavailable':
            self._warm_log('info', f"[WARM] {profile} 跳过：{result.get('reason') or '环境未构建'}", env=profile)
        elif status == 'cancelled':
            self._warm_log('info', f'[WARM] {profile} cancelled', env=profile)
        else:
            self._warm_log('warn', f"[WARM] {profile} {status}：{warm.describe(result)}", env=profile)

    def _warm_worker(self, profiles):
        # 预算：暖机是后台整理，不能无限占着机器；超时就只暖已经暖完的那几个。
        try:
            budget = float(os.environ.get('ATELIER_ENGINE_WARM_BUDGET', '240') or 240)
        except ValueError:
            budget = 240.0
        deadline = time.time() + budget
        for profile in profiles:
            if self.stopping or self.warm_cancel.is_set():
                break
            if time.time() >= deadline:
                self._warm_log('info', f'[WARM] 预算 {budget:.0f} 秒用完，停止后续暖机', env=profile)
                break
            self._warm_one(profile)

    def _start_warm(self):
        """域就绪后后台暖机；环境没建好就跳过，不触发构建。"""
        from domains.engines.environments import warm
        if warm.disabled():
            self._warm_log('info', '[WARM] 已关闭（ATELIER_ENGINE_WARM）')
            return
        needed = {declaration.env for declaration in self.engines.values()}
        profiles = [profile for profile in warm.WARM_ORDER if profile in needed]
        profiles += sorted(needed - set(profiles))
        with self.warm_lock:
            if self.warm_thread is not None and self.warm_thread.is_alive():
                return
            self.warm_thread = threading.Thread(target=self._warm_worker, args=(profiles,),
                                                name='engines-warm', daemon=True)
            self.warm_thread.start()

    def _prewarm_targets(self, raw):
        from domains.engines.environments import profiles
        aliases = {profile: profile for profile in profiles.EXECUTION_PROFILES}
        for declaration in self.engines.values():
            aliases[declaration.handler] = declaration.env
            aliases['engines.' + declaration.handler] = declaration.env
        if raw is None:
            ordered = []
            for declaration in self.engines.values():
                if declaration.env not in ordered:
                    ordered.append(declaration.env)
            return [(profile, profile) for profile in ordered]
        if not isinstance(raw, list):
            self._prewarm_log('warn', '[PREWARM] <invalid> failed: targets 必须是数组')
            return []
        resolved = []
        seen_profiles = set()
        for value in raw:
            if not isinstance(value, str) or not value.strip():
                self._prewarm_log('warn', '[PREWARM] <invalid> failed: target 必须是非空字符串')
                continue
            name = value.strip()
            profile = aliases.get(name)
            if profile is None:
                self._prewarm_log('warn', f'[PREWARM] {name} failed: 未知目标')
                continue
            if profile in seen_profiles:
                continue
            seen_profiles.add(profile)
            resolved.append((name, profile))
        return resolved

    def _prewarm_worker(self):
        from domains.engines.environments.profiles import ensure_python
        while True:
            with self.prewarm_lock:
                if not self.prewarm_queue:
                    self.prewarm_thread = None
                    self.prewarm_active = False
                    self.env_rate = 0
                    self._notify_env_progress()
                    return
                label, profile, needed_by = self.prewarm_queue.pop(0)

            def emit(text):
                self.env_progress_log = text
                self._prewarm_log('info', f'[PREWARM] {label} building: {text}', env=profile)

            try:
                ensure_python(profile, needed_by=needed_by, emit=emit)
            except BaseException as error:
                with self.prewarm_lock:
                    self.prewarm_state[label] = 'failed'
                    self.prewarm_profiles[profile] = 'failed'
                self._prewarm_log('warn', f'[PREWARM] {label} failed: {error}', env=profile)
            else:
                with self.prewarm_lock:
                    self.prewarm_state[label] = 'ready'
                    self.prewarm_profiles[profile] = 'ready'
                self._prewarm_log('info', f'[PREWARM] {label} ready', env=profile)
                self._warm_one(profile)
            self.environment_plan_snapshot()
            self._notify_env_progress()

    def _queue_prewarm(self, targets, plan):
        """把目标排进构建队列；已就绪/已在队里的不再排。"""
        from domains.engines.environments.profiles import EnvironmentUnavailable, python_for
        started = 0
        with self.prewarm_lock:
            for label, profile in targets:
                if self.prewarm_state.get(label) in ('building', 'ready', 'failed'):
                    continue
                try:
                    python_for(profile)
                except EnvironmentUnavailable:
                    self.prewarm_state[label] = 'building'
                    self.prewarm_profiles[profile] = 'building'
                    self.prewarm_queue.append(
                        (label, profile, tuple(plan.by_environment.get(profile, ()))))
                    started += 1
                    self._prewarm_log('info', f'[PREWARM] {label} building', env=profile)
                except Exception as error:
                    self.prewarm_state[label] = 'failed'
                    self.prewarm_profiles[profile] = 'failed'
                    self._prewarm_log('warn', f'[PREWARM] {label} failed: {error}', env=profile)
                else:
                    # 已就绪时不写日志，避免每次更新重复出现 ready 行。
                    self.prewarm_state[label] = 'ready'
                    self.prewarm_profiles[profile] = 'ready'
            if started and (self.prewarm_thread is None or not self.prewarm_thread.is_alive()):
                self.prewarm_thread = threading.Thread(
                    target=self._prewarm_worker, name='engines-prewarm', daemon=True)
                self.prewarm_thread.start()
                if not self.prewarm_active:
                    self.prewarm_active = True
                    self.env_rate = 0
                    threading.Thread(target=self._sample_env_rate,
                                     name='engines-env-rate', daemon=True).start()
        self._notify_env_progress()
        return started

    def prewarm(self, msg):
        """统一预热处理器：非阻塞准备本域环境，重复请求幂等。

        targets/envs 省略 = 按管线声明只建**缺的**（`ATELIER_ENV_PLAN=static` 时退回
        静态清单全建）；显式 targets 仍然照办，引擎名与 profile 名都接受。
        """
        data = msg.data or {}
        if 'targets' in data:
            raw_targets = data.get('targets')
        elif 'envs' in data:
            # 兼容 env 阶段旧载荷：envs 空数组表示全部。
            raw_targets = data.get('envs') or None
        else:
            raw_targets = None
        targets = self._prewarm_targets(raw_targets)
        plan = self.environment_plan_snapshot(reason='prewarm')
        if raw_targets is None:
            self.prewarm_requested = True
            if environment_plan.mode() == environment_plan.MODE_AUTO:
                targets = [(profile, profile) for profile in plan.missing]
        self._plan_log('info', f'{plan.summary()}（触发：prewarm；本次构建 {len(targets)} 个：'
                               f'{[profile for _, profile in targets]}）')
        return {'started': self._queue_prewarm(targets, plan)}

    def cancel(self, msg):
        """Cancel the queued or running invocation identified by call_id."""
        entry = self.active.get(msg.data['call_id'])
        if entry:
            entry['cancel'].set()
        return {'cancel_requested': bool(entry)}

    async def save(self, call_id, record):
        await self.sdk.storage_insert(call_id, 'engines_invocations', record, upsert=True)

    async def invoke(self, declaration, msg):
        """引擎入口:按 op 分派四种操作(load / infer / unload / batch)。

        · load    载入模型并占用本域执行槽位,返回 session_id;
        · infer   会话存在时复用已载模型(不卸载),否则一次性载入-推理-卸载;
        · unload  卸载会话并释放槽位;
        · batch   一次发一批 item,并发宽度由引擎按声明显存与硬件自行决定。
        """
        if not self.ready or self.stopping:
            raise RuntimeError('引擎域未就绪或正在关闭')
        if getattr(declaration, 'deprecated', ''):
            self._warn_deprecated(declaration)
        data = msg.data
        op = data.get('op', 'infer')
        if op not in ('load', 'infer', 'unload', 'batch'):
            raise ValueError(f'未知引擎操作 {op}；可用 load / infer / unload / batch')
        call_id = data.get('call_id') or msg.message_id
        if not isinstance(call_id, str):
            raise TypeError('call_id 必须为字符串')
        if call_id in self.active:
            raise ValueError('引擎调用已在排队或执行')
        key = (msg.source_domain, declaration.handler)
        if op == 'batch' and getattr(declaration, 'multi_stage', False):
            raise ValueError(f'MULTI_STAGE_NO_BATCH: {declaration.handler} 在一次调用内部串多个模型阶段，'
                             '逐项批量会把每个阶段重复载入 N 次；请把多个目标放进单次 kwargs（如 ratios），'
                             '或由管线串行多次调用')
        if op == 'load':
            return await self._session_load(declaration, msg, key, call_id, data)
        if op == 'unload':
            return await self._session_unload(key, call_id)
        session = self.sessions.get(key) if op == 'infer' else None
        mode = 'batch' if op == 'batch' else ('session' if session is not None else 'infer')
        return await self._execute(declaration, msg, call_id, data, mode=mode, session=session)

    def _warn_deprecated(self, declaration):
        """弃用引擎仍可调用，但每个引擎只告警一次，避免刷日志。"""
        warned = getattr(self, '_deprecated_warned', None)
        if warned is None:
            self._deprecated_warned = warned = set()
        if declaration.handler in warned:
            return
        warned.add(declaration.handler)
        self.sdk.logger.warn(f'引擎 {declaration.handler} 已弃用：{declaration.deprecated}',
                             component=declaration.handler, layer='ENGINES')

    async def _execute(self, declaration, msg, call_id, data, *, mode, session=None):
        init, args, kwargs = data.get('init', {}), data.get('args', []), data.get('kwargs', {})
        items = data.get('items')
        collect_errors = data.get('collect_errors', False)
        progress = data.get('progress')
        if progress is not None:
            if not isinstance(progress,dict) or progress.get('target')!=f'{msg.source_domain}.engine_progress':
                raise ValueError('进度回传目标必须属于调用来源域')
            if any(not isinstance(progress.get(k),(int,float)) or not 0<=progress[k]<=1 for k in ('start','end')):
                raise ValueError('进度范围必须在 0..1')
        if not isinstance(collect_errors, bool):
            raise TypeError('collect_errors 必须是布尔值')
        if not isinstance(init, dict) or not isinstance(args, list) or not isinstance(kwargs, dict):
            raise TypeError('引擎参数形状应为 init 对象、args 数组、kwargs 对象')
        # 会话级系统文本：load 时设定一次，infer 可省略；会话内更换会打断前缀缓存，直接拒绝。
        if session is not None and session.system is not None:
            if kwargs.get('system') not in (None, session.system):
                raise ValueError('SYSTEM_CHANGED 会话内不允许更换系统提示词')
            kwargs = {**kwargs, 'system': session.system}
        else:
            system = _validate_system(kwargs.get('system'))
            if system is not None:
                kwargs = {**kwargs, 'system': system}
        if mode == 'batch':
            if not isinstance(items, list) or not items:
                raise ValueError('batch 需要非空 items 列表')
            if args or kwargs or data.get('batch') is not None:
                raise ValueError('batch 不能与 args/kwargs 同时提供')
            for item in items:
                if not isinstance(item, dict) or set(item) - {'args', 'kwargs'}:
                    raise ValueError('每个 batch 项必须是 {args?, kwargs?}')
                if not isinstance(item.get('args', []), list) or not isinstance(item.get('kwargs', {}), dict):
                    raise ValueError('batch 项的 args 必须是数组、kwargs 必须是对象')
        elif items is not None:
            raise ValueError('只有 batch 操作接受 items')
        fingerprint = hashlib.sha256(json.dumps([declaration.handler, mode, init, args, kwargs, items, collect_errors, progress],
                                                sort_keys=True, allow_nan=False).encode()).hexdigest()
        # 管线传参用引擎数据引用（$engine_data）表达图片/数组：先还原成真实对象，
        # 否则下面给 worker 重新编码时会撞上"保留字段"校验。
        codec = self._codec()
        try:
            init, args, kwargs = codec.decode(init), codec.decode(args), codec.decode(kwargs)
            if items is not None:
                items = codec.decode(items)
        except Exception as exc:  # noqa: BLE001
            raise ValueError(f'引擎参数中的数据引用无法解析: {exc}') from exc
        from domains.engines.base import c4_media
        c4_outputs = {}
        if c4_media.has_ref(kwargs):
            kwargs, c4_outputs = await self._c4_prepare(declaration.handler, kwargs)
        if isinstance(items, list) and any(
                isinstance(item, dict) and c4_media.has_ref(item.get('kwargs') or {})
                for item in items):
            prepared_items = []
            for item in items:
                entry = dict(item)
                item_kwargs = entry.get('kwargs') or {}
                if c4_media.has_ref(item_kwargs):
                    entry['kwargs'], extra = await self._c4_prepare(
                        declaration.handler, dict(item_kwargs))
                    c4_outputs.update(extra)
                prepared_items.append(entry)
            items = prepared_items

        async def c4_finish(value):
            return await self._c4_finalize(value, c4_outputs) if c4_outputs else value

        entry = {'cancel': Cancellation(), 'engine': declaration.handler, 'status': 'queued',
                 'source': msg.source_domain, 'message_id': msg.message_id,
                 'logical_id': getattr(msg, 'logical_id', None),
                 'log_state': {'component': declaration.handler}}
        self.active[call_id] = entry  # Reserve before any await, including storage I/O.
        record = None
        try:
            runtime_settings = await self.settings('general')
            settings = {key: value for key, value in runtime_settings.items()
                        if key not in ('huggingface_token', 'models_dir', 'ollama_token')} if declaration.name in {
                'LLMBaseEngine', 'LLMGeneralEngine', 'TranslationEngine', 'EmbeddingEngine',
                'CuratorEngine', 'DirectorEngine', 'NewsCollectEngine'} else {}
            old = await self.records(record_id=call_id)
            if old:
                if old[0].get('request_hash') != fingerprint:
                    raise ValueError('相同 call_id 的引擎或参数冲突')
                if old[0]['status'] == 'succeeded':
                    return old[0]['output']
                raise ValueError('该业务调用已终止，重试请使用新 call_id')
            record = {key: data[key] for key in ('job_id', 'attempt', 'step') if key in data}
            record.update(call_id=call_id, engine=declaration.handler, request_hash=fingerprint,
                          status='queued', message_id=msg.message_id, logical_id=getattr(msg, 'logical_id', None),
                          source_domain=msg.source_domain, queued_at=time.time(), domain_pid=os.getpid())
            record.update(op=mode, batch_size=len(items) if mode == 'batch' else 1)
            record.update(stage='queued', stage_at=record['queued_at'])
            await self.save(call_id, record)
            await self._execution_stage(call_id, {'stage': 'queued', 'stage_at': record['queued_at']}, record)
            from contextlib import asynccontextmanager

            @asynccontextmanager
            async def acquire_slot():
                # 会话模式下槽位由 load 持有,推理只借用,不重复获取。
                if mode == 'session':
                    yield
                    return
                async with execution_slot(self.execution, entry['cancel']):
                    yield

            async with acquire_slot():
                if self.stopping:
                    raise RuntimeError('引擎域已停止推理（关闭中或资源释放失败）')
                if entry['cancel'].is_set():
                    raise EngineCancelled('排队中的引擎调用已取消')
                record.update(status='running', started_at=time.time(), completed_items=0)
                entry['status'] = 'running'
                entry['log_state'] = {'component': declaration.handler, 'started_at': record['started_at'], 'completed_items': 0, 'batch_size': len(items) if mode == 'batch' else 1}
                if mode == 'batch':
                    # 调用级生命周期:载入与执行同属一次调用,共用 call_id 做配对。
                    self.sdk.logger.info(f'引擎调用开始 {declaration.handler}，共 {len(items)} 项',
                                         component=declaration.handler, layer='ENGINES',
                                         phase=f'call:start:{call_id}')
                else:
                    self.sdk.logger.info(f'引擎调用开始 {declaration.handler}',
                                         component=declaration.handler, layer='ENGINES',
                                         phase=f'call:start:{call_id}')
                await self.save(call_id, record)
                loop=asyncio.get_running_loop()

                def on_progress(done,total):
                    record['completed_items'] = done
                    entry['log_state']['completed_items'] = done
                    self._emit_call_progress(call_id, declaration.handler, total, done,
                                             message=f'{declaration.handler} {done}/{total} 项')
                    entry['log_state']['progress_open'] = True
                    self.sdk.logger.info(f'批量执行 {done}/{total}', ephemeral=True,
                                         key=f'call:{call_id}', frac=done/total,
                                         component=declaration.handler)
                    if progress is not None:
                        fraction=progress['start']+(progress['end']-progress['start'])*done/total
                        # 进度是旁路信息：异步投递、失败只记日志，绝不阻塞/打断正在执行的推理。
                        future = asyncio.run_coroutine_threadsafe(self.sdk.request(progress['target'],'Volatile',data={
                            'job_id':data['job_id'],'attempt':data['attempt'],'message_id':msg.message_id,
                            'fraction':fraction,'message':f'{declaration.handler} {done}/{total}'}),loop)
                        def _discard(fut):
                            try:
                                fut.result()   # 只消费异常，静默丢弃：进度是旁路信息
                            except Exception:  # noqa: BLE001
                                pass
                        future.add_done_callback(_discard)

                def run():
                    event = self._worker_events(call_id, loop, record, on_progress)
                    codec = self._codec()
                    common = {'engine': declaration.name, 'init': codec.encode(init), 'settings': settings,
                        'input_root': str(self.project_root / 'pipelines-artifacts')
                            if msg.source_domain == 'pipelines' else str(self.data.root)}
                    if mode == 'session':
                        # 会话模式:槽位与 worker 由 load 持有,这里只发推理,不卸载。
                        # 每个 infer 切换 call_id,让 worker 内部日志挂到当前调用卡。
                        with session.lock:
                            session.infers += 1
                            session.current_call_id = call_id
                            try:
                                output = session.worker.request(
                                    'infer', call_id=call_id,
                                    args=codec.encode(args), kwargs=codec.encode(kwargs))
                            finally:
                                session.current_call_id = session.load_call_id
                        json.dumps(output, allow_nan=False)
                        return output
                    if declaration.name in SERVICE_ENGINES:
                        # 纯外部服务引擎：复用常驻 worker 进程，但仍在外层执行槽位内。
                        def body(worker):
                            record['worker_pid'] = worker.worker_pid
                            if mode == 'batch':
                                payload = [{'args': item.get('args', []), 'kwargs': item.get('kwargs', {})}
                                           for item in items]
                                output = worker.request('map_concurrent', **common,
                                    items=codec.encode(payload), collect_errors=collect_errors, auto_width=True)
                            else:
                                worker.request('open', **common)
                                output = worker.request('infer', args=codec.encode(args), kwargs=codec.encode(kwargs))
                            try:
                                worker.request('unload')   # 只卸载引擎，常驻进程继续复用
                            except Exception:
                                pass
                            json.dumps(output, allow_nan=False)
                            return output
                        return self.service_worker.call(
                            runtime_settings, entry['cancel'].is_set, event, call_id, body)
                    with WorkerSession(declaration.env, cpu_only=declaration.cpu_only,
                        cancelled=entry['cancel'].is_set, on_event=event, call_id=call_id,
                        runtime_settings=runtime_settings) as worker:
                        record['worker_pid'] = worker.worker_pid
                        if mode == 'batch':
                            # 并发宽度由引擎按显存声明与硬件自行决定(auto_width),调用方不做选择。
                            payload = [{'args': item.get('args', []), 'kwargs': item.get('kwargs', {})}
                                       for item in items]
                            output = worker.request('map_concurrent', **common,
                                items=codec.encode(payload), collect_errors=collect_errors, auto_width=True)
                        else:
                            worker.request('open', **common)
                            output = worker.request('infer', args=codec.encode(args), kwargs=codec.encode(kwargs))
                        worker.finish()
                        json.dumps(output, allow_nan=False)
                        return output

                output = await self._run_worker(run, entry)
                record.update(status='succeeded', output=output)
                return await c4_finish(output)
        except BaseException as exc:
            if record is not None:
                record.update(status='cancelled' if entry['cancel'].is_set() or isinstance(exc, asyncio.CancelledError)
                              else 'failed', error=str(exc) or type(exc).__name__)
            raise
        finally:
            try:
                if record is not None:
                    record['finished_at'] = time.time()
                    await self._execution_stage(call_id, {'stage': record['status'], 'stage_at': record['finished_at']}, record)
                    if mode == 'batch' and record.get('started_at') is not None:
                        state = {'succeeded': 'finish', 'cancelled': 'cancel', 'failed': 'fail'}.get(record['status'], 'fail')
                        label = {'finish': '完成', 'cancel': '已取消', 'fail': '失败'}[state]
                        elapsed = record['finished_at'] - record['started_at']
                        _done = len(items) if record['status'] == 'succeeded' else min(int(record.get('completed_items') or 0), len(items))
                        self._log_call_end(state, f'引擎调用{label} {declaration.handler}，共 {len(items)} 项，完成 {_done}/{len(items)} 项，耗时 {elapsed:.2f} 秒',
                                           declaration.handler, call_id, record)
                    elif record.get('started_at') is not None:
                        state = {'succeeded': 'finish', 'cancelled': 'cancel', 'failed': 'fail'}.get(record['status'], 'fail')
                        label = {'finish': '完成', 'cancel': '已取消', 'fail': '失败'}[state]
                        elapsed = record['finished_at'] - record['started_at']
                        _done = 1 if record['status'] == 'succeeded' else 0
                        self._log_call_end(state, f'引擎调用{label} {declaration.handler}，完成 {_done}/1 项，耗时 {elapsed:.2f} 秒',
                                           declaration.handler, call_id, record)
                    await self.save(call_id, record)
            finally:
                self.active.pop(call_id, None)

    # ── 会话模式(load / infer / unload)──────────────────────────────────────

    def _codec(self):
        if getattr(self, '_engine_codec', None) is None:
            self._engine_codec = EngineData(self.project_root / 'engine-artifacts', self.project_root / 'pipelines-artifacts')
        return self._engine_codec

    @staticmethod
    def _engine_settings(declaration, runtime_settings):
        if declaration.name in {'LLMBaseEngine', 'LLMGeneralEngine', 'TranslationEngine', 'EmbeddingEngine',
                                'CuratorEngine', 'DirectorEngine', 'NewsCollectEngine'}:
            return {k: v for k, v in runtime_settings.items()
                    if k not in ('huggingface_token', 'models_dir', 'ollama_token')}
        return {}

    def _release_slot(self):
        try:
            if self.execution.locked():
                self.execution.release()
        except RuntimeError:
            pass

    async def _session_load(self, declaration, msg, key, call_id, data):
        """载入模型并占用执行槽位;同一来源域对同一引擎重复 load 幂等返回已有会话。"""
        init = data.get('init', {})
        if not isinstance(init, dict):
            raise TypeError('init 必须是对象')
        system = _validate_system(data.get('system'))

        def existing_reply(session):
            if system is not None and session.system is not None and system != session.system:
                raise ValueError('SYSTEM_CHANGED 会话已建立，不能更换系统提示词')
            return {'op': 'load', 'session_id': session.session_id, 'engine': declaration.name,
                    'reused': True, 'device': session.device, 'pid': session.pid,
                    'infers': session.infers}

        # 已有同名会话直接复用（无锁读快照即可）。
        existing = self.sessions.get(key)
        if existing is not None:
            return existing_reply(existing)
        # 等执行槽位时必须**放开** session_lock：槽位由另一个会话持有时这里会长时间排队，
        # 而 unload 也要拿 session_lock —— 抱着锁等槽位会让整个引擎域自锁，
        # 连 unload 都进不来（真实故障：一次多余的 load 把实例钉死，只能重启）。
        await self.execution.acquire()
        async with self.session_lock:
            # 排队期间可能已经有别的 load 建好了同名会话，检查一次并让出刚占的槽位。
            existing = self.sessions.get(key)
            if existing is not None:
                self._release_slot()
                return existing_reply(existing)
            worker = None
            session = None
            from domains.engines.base import kernel_logging
            from domains.engines.execution.worker_context import relay_event

            def on_event(event):
                """把会话 worker 的内部日志挂到当前 load/infer 的 call_id。"""
                if event.get('event') != 'log':
                    relay_event(event)
                    return
                record = dict(event.get('record') or {})
                cid = session.current_call_id if session is not None else call_id
                phase = record.get('phase') or ''
                if cid:
                    record['phase'] = (kernel_logging.canonical_phase(phase, cid)
                                       if phase else f'scope:detail:{cid}')
                relay_event({**event, 'record': record})

            self.sdk.logger.info(f'引擎会话载入开始 {declaration.handler}',
                                 component=declaration.handler, layer='ENGINES',
                                 phase=f'call:start:{call_id}')
            try:
                runtime_settings = await self.settings('general')
                settings = self._engine_settings(declaration, runtime_settings)
                worker = WorkerSession(declaration.env, cpu_only=declaration.cpu_only,
                    cancelled=lambda: False, on_event=on_event, call_id=call_id)
                codec = self._codec()
                info = await asyncio.to_thread(worker.request, 'open', engine=declaration.name,
                    init=codec.encode(init), settings=settings,
                    input_root=str(self.project_root / 'pipelines-artifacts')
                    if msg.source_domain == 'pipelines' else str(self.data.root))
                session = _Session(key, declaration, worker, msg.source_domain, info,
                                   await self._owner_instance(msg.source_domain), system=system,
                                   load_call_id=call_id)
                self.sessions[key] = session
                self.sdk.logger.info(
                    f'引擎会话已载入 {declaration.handler}（来源域 {msg.source_domain}，设备 {session.device}，PID {session.pid}），占用执行槽位',
                    component=declaration.handler, layer='ENGINES', phase=f'scope:detail:{call_id}')
                self.sdk.logger.info(
                    f'引擎会话载入完成 {declaration.handler}',
                    component=declaration.handler, layer='ENGINES', phase=f'call:finish:{call_id}')
                return {'op': 'load', 'session_id': session.session_id, 'engine': declaration.name,
                        'reused': False, 'device': session.device, 'pid': session.pid,
                        'model_source': (info or {}).get('model_source'), 'infers': 0}
            except BaseException:
                self.sdk.logger.info(f'引擎会话载入失败 {declaration.handler}',
                                     component=declaration.handler, layer='ENGINES',
                                     phase=f'call:fail:{call_id}')
                if worker is not None:
                    try:
                        worker.close()
                    except Exception:  # noqa: BLE001
                        pass
                self._release_slot()
                raise

    async def _session_unload(self, key, call_id=None):
        async with self.session_lock:
            session = self.sessions.pop(key, None)
        if session is None:
            return {'op': 'unload', 'engine': key[1], 'released': True, 'session_id': None, 'infers': 0}
        try:
            await asyncio.to_thread(session.worker.finish)
        finally:
            if session.slot_held:
                session.slot_held = False
                self._release_slot()
        self.sdk.logger.info(
            f'引擎会话已卸载 {session.declaration.handler}（来源域 {session.owner}，共推理 {session.infers} 次），释放执行槽位',
            component=session.declaration.handler, layer='ENGINES',
            phase=(f'scope:detail:{session.load_call_id}' if session.load_call_id
                   else f'scope:detail:{call_id or "-"}'))
        return {'op': 'unload', 'engine': session.declaration.handler, 'released': True,
                'session_id': session.session_id, 'infers': session.infers}

    def _instance_from_state(self, domain_id):
        state = self.domain_state
        if not isinstance(state, dict):
            return None
        for item in state.get('domains') or []:
            if str(item.get('domain_id')) == domain_id:
                value = item.get('instance_id')
                return str(value) if isinstance(value, int) else None
        return None

    async def _owner_instance(self, domain_id):
        """来源域当前代际（instance_id）：优先用已收到的域状态快照，缺失时回查 Runtime。"""
        instance = self._instance_from_state(domain_id)
        if instance is not None:
            return instance
        try:
            info = (await self.sdk.query_runtime(domain=domain_id)).get('domain')
        except Exception:  # noqa: BLE001 - 取不到代际时退化为只按域判活
            return None
        value = (info or {}).get('instance_id')
        return str(value) if isinstance(value, int) else None

    async def _prune_sessions(self, details):
        """来源域下线或重启（instance_id 变化）时自动卸载它占用的引擎会话。"""
        domains = details.get('domains') if isinstance(details, dict) else None
        if not isinstance(domains, list) or not domains:
            return
        live = {}
        for item in domains:
            if str(item.get('status', '')).lower() not in ('active', 'spawning', 'starting', 'draining', 'candidate'):
                continue
            value = item.get('instance_id')
            live[str(item.get('domain_id'))] = str(value) if isinstance(value, int) else None
        stale = []
        for key, session in list(self.sessions.items()):
            owner = key[0]
            if owner not in live:
                stale.append((key, f'来源域 {owner} 已下线'))
            elif session.owner_instance and live[owner] and session.owner_instance != live[owner]:
                stale.append((key, f'来源域 {owner} 已重启（旧代际 {session.owner_instance} → 新代际 {live[owner]}）'))
        for key, reason in stale:
            try:
                await self._session_unload(key)
                self.sdk.logger.info(f'自动卸载引擎会话 {key[1]}：{reason}', component=key[1], layer='ENGINES')
            except Exception as error:  # noqa: BLE001
                self.sdk.logger.warn(f'{reason}，自动卸载 {key[1]} 失败：{error}', component=key[1], layer='ENGINES')

    async def boot(self):
        # C4：引擎产物写自己的对象；写模式落到域根外的暂存区，close 时自动 put。
        self.sdk.enable_file_interception()
        from domains.engines.control.settings_registration import register_settings
        self.settings_registration = asyncio.create_task(register_settings(self.sdk), name='settings-registration')
        self.settings_registration.add_done_callback(lambda task: self.sdk.logger.error(f'设置注册失败: {task.exception()}', layer='ENGINES', component='Settings') if not task.cancelled() and task.exception() else None)
        for status in ('queued', 'running'):
            for record in await self.records(filter={'status': status}):
                finished_at = time.time()
                await self.save(record['call_id'], {**record, 'status': 'failed',
                                'error': '引擎域实例中断', 'finished_at': finished_at,
                                'stage': 'failed', 'stage_at': finished_at})
        self.owner_epoch = await self._runtime_epoch()
        self.ready = True
        try:
            await self.sdk.subscribe_observer()
        except Exception as error:  # noqa: BLE001 - 观察流不可用不阻塞启动
            self.sdk.logger.warn(f'订阅域状态事件失败，管线域重连补推不可用: {error}', layer='ENGINES', component='Capabilities')
        self._watch_domain_state()
        self.capability_publisher = asyncio.create_task(
            self._publish_capabilities_on_start(), name='engine-capability-publisher')
        self.sdk.logger.info(f'引擎域就绪，动态注册 {len(self.engines)} 个引擎，执行并发=1', layer='ENGINES', component='Assembly')
        self.environment_plan_snapshot(log=True, reason='boot')
        self._notify_env_progress()
        self._start_warm()

    def _watch_domain_state(self):
        """订阅域状态快照:来源域下线时自动卸载它占用的引擎会话。"""
        self.loop = asyncio.get_running_loop()

        def on_observation(event):
            try:
                if not isinstance(event, dict) or event.get('message_type') != 'DomainStateSnapshot':
                    return
                details = event.get('details') or {}
                self.domain_state = details
                loop = self.loop
                if loop is None or loop.is_closed():
                    return
                loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._prune_sessions(details)))
                pipelines = next((item for item in (details.get('domains') or [])
                                  if item.get('domain_id') == 'pipelines'), None)
                if pipelines and str(pipelines.get('status', '')).lower() == 'active':
                    instance = str(pipelines.get('instance_id'))
                    if self.pipelines_instance != instance:
                        # 消费者重连（重启/新上线）不会来问，这里补推一次能力快照。
                        self.pipelines_instance = instance
                        loop.call_soon_threadsafe(lambda: asyncio.ensure_future(self._publish_capabilities_on_start()))
            except Exception:  # noqa: BLE001
                pass

        self.sdk.on_observation(on_observation)

    def stop_work(self):
        self.stopping = True
        if self.capability_publisher is not None:
            self.capability_publisher.cancel()
        self.warm_cancel.set()   # 停域时不再暖机（子进程会被 warm_profile 结束掉）
        for entry in self.active.values():
            entry['cancel'].set()
        self.tool_worker.close()
        self.service_worker.close()
        for key in list(self.sessions):
            try:
                session = self.sessions.pop(key)
                session.worker.close()
            except Exception:  # noqa: BLE001
                pass

    async def serve(self):
        loop = asyncio.get_running_loop()
        def stop():
            self.stop_work()
            asyncio.create_task(self.sdk.shutdown())
        for sig in (signal.SIGTERM, signal.SIGINT):
            try:
                loop.add_signal_handler(sig, stop)
            except NotImplementedError:
                # Windows event loops use the standard signal callback instead.
                signal.signal(sig, lambda signum, frame: loop.call_soon_threadsafe(stop))
        await self.sdk.run_async(on_start=self.boot, on_close=self.stop_work)


async def main():
    await EngineDomain().serve()
