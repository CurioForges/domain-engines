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
from domains.engines.execution.worker_client import WorkerSession
from domains.engines.control.catalog import discover
from domains.engines.execution.message_data import EngineData


class EngineCancelled(Exception):
    pass


class EngineDomain:
    def __init__(self, sdk=None, catalog=None):
        self.sdk = sdk or AtelierDomain(domain='engines')
        self.engines = discover() if catalog is None else catalog
        self.execution = asyncio.Lock()
        self.active = {}
        self.ready = False
        self.stopping = False
        self.owner_epoch = None
        self.capability_revision = 1
        self.capability_publisher = None
        self.settings_locations = {}
        self.data = EngineData(Path.cwd() / 'data' / 'engine-artifacts')
        # Existing model workers already reinject their structured logs into this logger.
        from atelier_core.core import logger
        logger.detach_console()
        logging.getLogger(logger.ROOT).addHandler(self.sdk.attach_stdlib_logging())
        for name, fn in [('ping', self.ping), ('catalog', self.catalog),
                         ('consumer_ready', self.consumer_ready),
                         ('inspect', self.inspect), ('cancel', self.cancel)]:
            self.sdk.handler(name)(fn)
        for declaration in self.engines.values():
            self.register(declaration)
        self.sdk.handler('FfmpegTool')(self.media_metadata)
        for name in ('extract_audio','detect_pauses','normalize_video','ingest_video','probe_media','split_support','mux_media',
                     'term_capabilities','translate_terms','language_name','voice_ref_metrics','extract_audio_segment',
                     'score_audio_span','concat_audio','fit_audio_duration','mix_stems','measure_loudness'):
            self.sdk.handler(name)(getattr(self,name))
        for name in ('retime_video_batch','extract_video_slice','concat_videos','compress_videos'):
            self.sdk.handler(name)(getattr(self,name))
        self.sdk.handler('image_tool')(self.image_tool)
        self.sdk.handler('configure_ingest')(self.configure_ingest)
        self.ingest_config_lock = asyncio.Lock()
        self.source_probe_slots = asyncio.Semaphore(2)
        self.sdk.handler('probe_source')(self.probe_source)

    async def probe_source(self, msg):
        """只读探测单个视频来源。data={source:string}；返回ok/kind/source/title/thumbnail/duration/video或error，不下载媒体。"""
        if not self.ready or self.stopping:
            raise RuntimeError('引擎域未就绪或正在关闭')
        source = msg.data.get('source')
        if not isinstance(source, str) or not source.strip() or len(source) > 8192 or '\x00' in source:
            raise ValueError('source 必须是非空视频URL或服务器本地路径（最多8192字符）')
        source = source.strip()
        # Independent CPU metadata queue: never waits for or interrupts the model execution lock.
        async with self.source_probe_slots:
            config = await self.settings('ingest') if source.lower().startswith(('http://', 'https://')) else {}
            cancelled = threading.Event()
            entry = {'source': msg.source_domain, 'cancel': cancelled,
                     'log_state': {'component': 'SourceProbe'}}
            call_id = msg.message_id
            if call_id in self.active:
                raise ValueError('探测消息已在执行')
            self.active[call_id] = entry
            def run():
                with WorkerSession('hf4-media', cpu_only=True, cancelled=cancelled.is_set) as worker:
                    return worker.request('tool', module='source_probe', operation='probe_source',
                                          kwargs={'source': source, 'config': config})
            work = asyncio.create_task(asyncio.to_thread(run))
            try:
                return await asyncio.wait_for(asyncio.shield(work), timeout=45)
            except asyncio.TimeoutError:
                return {'ok': False, 'kind': 'remote' if config or source.startswith(('http://', 'https://')) else 'local',
                        'source': source, 'error': {'code': 'TIMEOUT', 'message': '视频来源探测超时，请稍后重试'}}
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

    async def _audio_tool(self,msg,operation,kwargs=None,module='audio_ops'):
        if not self.ready or self.stopping:raise RuntimeError('引擎域未就绪或正在关闭')
        call_id=msg.data.get('call_id') or msg.message_id
        if call_id in self.active:raise ValueError('调用已在排队或执行')
        entry={'source':msg.source_domain,'cancel':threading.Event(), 'log_state': {'component': None}}
        self.active[call_id]=entry
        try:
            async with self.execution:
                if entry['cancel'].is_set():raise EngineCancelled('调用已取消')
                def run():
                    with WorkerSession('hf4-media', cancelled=entry['cancel'].is_set,
                                       on_event=self._worker_event) as session:
                        result = session.request('tool', module=module, operation=operation,
                            kwargs=msg.data.get('kwargs', {}) if kwargs is None else kwargs,
                            input_root=str(Path.cwd()/'data/pipelines-artifacts')
                                if msg.source_domain == 'pipelines' else str(self.data.root))
                        session.finish()
                        return result
                work=asyncio.create_task(asyncio.to_thread(run))
                try:
                    output=await asyncio.shield(work)
                    if entry['cancel'].is_set():raise EngineCancelled('调用已取消')
                    return output
                except asyncio.CancelledError:
                    entry['cancel'].set()
                    while not work.done():
                        try:await asyncio.shield(work)
                        except asyncio.CancelledError:continue
                        except Exception:break
                    if not work.cancelled():work.exception()
                    raise
        finally:self.active.pop(call_id,None)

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
        result=await self.sdk.storage_query_async(domain=location['domain'],category=location['category'],
                                                  record_id=location['record_id'],limit=1)
        if len(result['items']) != 1:raise RuntimeError(f'Web 设置记录不存在: {section_id}')
        return result['items'][0]['data']

    async def llm_settings(self):
        return await self.settings('general')

    async def language_name(self,msg):
        """语言码转翻译引擎使用的语言名。kwargs: code；返回字符串，不加载模型。"""
        return await self._audio_tool(msg,'language_name',module='llm_ops')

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

    def _worker_event(self, event):
        if event['event'] == 'log':
            from atelier_core.core import logger
            record = event['record']
            if record.get('ephemeral'):
                self.sdk.logger.progress(record.get('message', ''),
                    **{key: record[key] for key in ('key', 'frac', 'waiting', 'done', 'layer', 'component') if key in record})
            else:
                logger.reinject(record)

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
                'active_calls': len(self.active), 'checked_at': time.time(),
                'executions': [{**entry.get('log_state', {}), 'call_id': call_id}
                               for call_id, entry in list(self.active.items())]}

    async def _runtime_epoch(self):
        info = await self.sdk.runtime.get_domain('engines', timeout=5)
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
        self.sdk.logger.warning('Pipeline 能力快照启动推送失败: %s', last_error,
                                layer='ENGINES', component='Capabilities')

    def catalog(self, msg):
        """查询引擎处理器地址与源码文档注释；介绍原样传递，不在注册时拼接接口文本。"""
        return {'engines': [item.public() for item in self.engines.values()], 'inference_concurrency': 1}

    async def records(self, **filters):
        data = await self.sdk.storage_query_async(category='engines_invocations', limit=2000, **filters)
        if len(data['items']) >= 2000:
            raise RuntimeError('调用审计查询超过当前窗口，请缩小查询范围')
        return [item['data'] for item in data['items']]

    async def inspect(self, msg):
        """按 job_id 查询调用审计；log_state=true 只返回批次和状态时间元数据，不返回推理载荷。查询不占推理锁。"""
        if msg.data.get('log_state') is True:
            keys=('call_id','engine','status','batch_size','started_at','finished_at','domain_pid','completed_items')
            return {'invocations': [{key: value for key,value in record.items() if key in keys}
                                    for record in await self.records()]}
        return {'invocations': await self.records(filter={'job_id': msg.data['job_id']})}

    def cancel(self, msg):
        """Cancel the queued or running invocation identified by call_id."""
        entry = self.active.get(msg.data['call_id'])
        if entry:
            entry['cancel'].set()
        return {'cancel_requested': bool(entry)}

    async def save(self, call_id, record):
        await self.sdk.storage_insert_async(call_id, 'engines_invocations', record, upsert=True)

    async def invoke(self, declaration, msg):
        if not self.ready or self.stopping:
            raise RuntimeError('引擎域未就绪或正在关闭')
        data = msg.data
        call_id = data.get('call_id') or msg.message_id
        if not isinstance(call_id, str):
            raise TypeError('call_id 必须为字符串')
        if call_id in self.active:
            raise ValueError('引擎调用已在排队或执行')
        init, args, kwargs = data.get('init', {}), data.get('args', []), data.get('kwargs', {})
        batch = data.get('batch')
        execution = data.get('execution','infer')
        collect_errors = data.get('collect_errors',False)
        progress = data.get('progress')
        if progress is not None:
            if not isinstance(progress,dict) or progress.get('target')!=f'{msg.source_domain}.engine_progress':
                raise ValueError('进度回传目标必须属于调用来源域')
            if any(not isinstance(progress.get(k),(int,float)) or not 0<=progress[k]<=1 for k in ('start','end')):
                raise ValueError('进度范围必须在 0..1')
        if not isinstance(collect_errors,bool) or collect_errors and execution!='map_concurrent':
            raise ValueError('collect_errors 仅适用于 map_concurrent')
        if execution not in ('infer','map_concurrent'):raise ValueError('未知引擎执行方式')
        if batch is not None:
            if args or kwargs or not isinstance(batch,list) or not batch:
                raise ValueError('batch 必须为非空调用列表，且不能同时提供 args/kwargs')
            for call in batch:
                if not isinstance(call,dict) or set(call)-{'args','kwargs'} or not isinstance(call.get('args',[]),list) or not isinstance(call.get('kwargs',{}),dict):
                    raise ValueError('每个 batch 项必须包含 args 数组及 kwargs 对象')
        if not isinstance(init, dict) or not isinstance(args, list) or not isinstance(kwargs, dict):
            raise TypeError('引擎参数形状应为 init 对象、args 数组、kwargs 对象')
        if execution=='map_concurrent' and (not batch or any(call.get('args') for call in batch)):
            raise ValueError('map_concurrent 需要仅 kwargs 的非空批次')
        fingerprint = hashlib.sha256(json.dumps([declaration.handler, init, args, kwargs, batch, execution,collect_errors,progress],
                                                sort_keys=True, allow_nan=False).encode()).hexdigest()
        entry = {'cancel': threading.Event(), 'engine': None, 'source': msg.source_domain}
        self.active[call_id] = entry  # Reserve before any await, including storage I/O.
        record = None
        try:
            settings = await self.llm_settings() if declaration.name in {
                'LLMBaseEngine', 'LLMGeneralEngine', 'TranslationEngine', 'EmbeddingEngine',
                'CuratorEngine', 'DirectorEngine', 'NewsCollectEngine', 'CoverEngine'} else {}
            old = await self.records(record_id=call_id)
            if old:
                if old[0].get('request_hash') != fingerprint:
                    raise ValueError('相同 call_id 的引擎或参数冲突')
                if old[0]['status'] == 'succeeded':
                    return old[0]['output']
                raise ValueError('该业务调用已终止，重试请使用新 call_id')
            record = {key: data[key] for key in ('job_id', 'attempt', 'step') if key in data}
            record.update(call_id=call_id, engine=declaration.handler, request_hash=fingerprint,
                          status='queued', message_id=msg.message_id, logical_id=msg.logical_id,
                          source_domain=msg.source_domain, queued_at=time.time(), domain_pid=os.getpid())
            record.update(execution=execution, batch_size=len(batch) if batch is not None else 1)
            await self.save(call_id, record)
            async with self.execution:
                if self.stopping:
                    raise RuntimeError('引擎域已停止推理（关闭中或资源释放失败）')
                if entry['cancel'].is_set():
                    raise EngineCancelled('排队中的引擎调用已取消')
                record.update(status='running', started_at=time.time(), completed_items=0)
                entry['log_state'] = {'component': declaration.handler, 'started_at': record['started_at'], 'completed_items': 0, 'batch_size': len(batch) if batch is not None else 1}
                if batch is not None:
                    self.sdk.logger.info(f'批量执行开始，共 {len(batch)} 项', component=declaration.handler,
                                         phase=f'batch:start:{call_id}')
                await self.save(call_id, record)
                loop=asyncio.get_running_loop()

                def on_progress(done,total):
                    record['completed_items'] = done
                    entry['log_state']['completed_items'] = done
                    self.sdk.logger.progress(f'批量执行 {done}/{total}', key=f'batch:{call_id}',
                                             frac=done/total, component=declaration.handler)
                    if progress is not None:
                        fraction=progress['start']+(progress['end']-progress['start'])*done/total
                        asyncio.run_coroutine_threadsafe(self.sdk.request(progress['target'],'Volatile',data={
                            'job_id':data['job_id'],'attempt':data['attempt'],'message_id':msg.message_id,
                            'fraction':fraction,'message':f'{declaration.handler} {done}/{total}'}),loop).result(timeout=30)

                def run():
                    def event(message):
                        if message['event'] == 'progress':
                            on_progress(message['done'], message['total'])
                        else:
                            self._worker_event(message)
                    with WorkerSession(declaration.env, cpu_only=declaration.cpu_only,
                        cancelled=entry['cancel'].is_set, on_event=event) as session:
                        record['worker_pid'] = session.process.pid
                        common = {'engine': declaration.name, 'init': init, 'settings': settings,
                            'input_root': str(Path.cwd()/'data/pipelines-artifacts')
                                if msg.source_domain == 'pipelines' else str(self.data.root)}
                        if execution == 'map_concurrent':
                            output = session.request('map_concurrent', **common,
                                items=[call.get('kwargs', {}) for call in batch], collect_errors=collect_errors)
                        else:
                            session.request('open', **common)
                            if batch is None:
                                output = session.request('infer', args=args, kwargs=kwargs)
                            else:
                                output = []
                                for call in batch:
                                    output.append(session.request('infer', args=call.get('args', []),
                                                                  kwargs=call.get('kwargs', {})))
                                    on_progress(len(output), len(batch))
                        session.finish()
                        json.dumps(output, allow_nan=False)
                        return output

                work = asyncio.create_task(asyncio.to_thread(run))
                try:
                    output = await asyncio.shield(work)
                except asyncio.CancelledError:
                    entry['cancel'].set()
                    # Cancelling an await does not stop a native worker. Hold the execution lock until it exits.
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
                record.update(status='succeeded', output=output)
                return output
        except BaseException as exc:
            if record is not None:
                record.update(status='cancelled' if entry['cancel'].is_set() or isinstance(exc, asyncio.CancelledError)
                              else 'failed', error=str(exc) or type(exc).__name__)
            raise
        finally:
            try:
                if record is not None:
                    record['finished_at'] = time.time()
                    if batch is not None and record.get('started_at') is not None:
                        state = {'succeeded': 'finish', 'cancelled': 'cancel', 'failed': 'fail'}.get(record['status'], 'fail')
                        self.sdk.logger.info(f'批量执行{record["status"]}，共 {len(batch)} 项',
                                             component=declaration.handler, phase=f'batch:{state}:{call_id}')
                        self.sdk.logger.progress('', key=f'batch:{call_id}', component=declaration.handler, done=True)
                    await self.save(call_id, record)
            finally:
                self.active.pop(call_id, None)

    async def boot(self):
        from domains.engines.control.settings_registration import register_settings
        self.settings_registration = asyncio.create_task(register_settings(self.sdk), name='settings-registration')
        self.settings_registration.add_done_callback(lambda task: self.sdk.logger.error('设置注册失败: %s', task.exception(), layer='ENGINES', component='Settings') if not task.cancelled() and task.exception() else None)
        for status in ('queued', 'running'):
            for record in await self.records(filter={'status': status}):
                await self.save(record['call_id'], {**record, 'status': 'failed',
                                'error': '引擎域实例中断', 'finished_at': time.time()})
        self.owner_epoch = await self._runtime_epoch()
        self.ready = True
        self.capability_publisher = asyncio.create_task(
            self._publish_capabilities_on_start(), name='engine-capability-publisher')
        self.sdk.logger.info(f'引擎域就绪，动态注册 {len(self.engines)} 个引擎，执行并发=1', layer='ENGINES', component='Assembly')

    def stop_work(self):
        self.stopping = True
        if self.capability_publisher is not None:
            self.capability_publisher.cancel()
        for entry in self.active.values():
            entry['cancel'].set()

    async def serve(self):
        loop = asyncio.get_running_loop()
        def stop():
            self.stop_work()
            asyncio.create_task(self.sdk.shutdown())
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop)
        await self.sdk.run_async(on_start=self.boot, on_close=self.stop_work)


async def main():
    await EngineDomain().serve()
