"""Single protocol boundary for chat, vision, embeddings and local model lifecycle."""
from __future__ import annotations

import logging
import base64
import ipaddress
import mimetypes
import os
import math
import random
from email.utils import parsedate_to_datetime
from pathlib import Path
import time
from urllib.parse import urlsplit, urlunsplit

logger = logging.getLogger(__name__)


def endpoint(host):
    """Only literal loopback hosts without /v1 may use native Ollama.

    设置里的地址按 host[:port] 书写（如 127.0.0.1:11434），协议头可省略；
    这里统一补齐 http://，避免把裸地址误判成非法 URL。
    """
    host = str(host or "").strip()
    if host and "://" not in host:
        host = "http://" + host
    parsed = urlsplit(host)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise ValueError('LLM 地址必须是 http 或 https URL')
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('LLM 地址不能包含凭据、查询参数或片段；请在 Token 字段配置凭据')
    name = parsed.hostname.lower()
    try:
        loopback = ipaddress.ip_address(name).is_loopback
    except ValueError:
        loopback = name == 'localhost'
    path = parsed.path.rstrip('/')
    base = urlunsplit((parsed.scheme, parsed.netloc, path, '', ''))
    compatible = base if path.endswith('/v1') else base + '/v1'
    return base, compatible, loopback and not path.endswith('/v1')


def _image_url(value):
    if isinstance(value, str) and value.lower().startswith(('data:', 'http://', 'https://')):
        return value
    mime = None
    if isinstance(value, Path):
        mime = mimetypes.guess_type(value.name)[0]
        raw = value.read_bytes()
    else:
        raw = value if isinstance(value, bytes) else base64.b64decode(value, validate=True)
    if mime is None:
        mime = ('image/jpeg' if raw.startswith(b'\xff\xd8') else
                'image/gif' if raw.startswith(b'GIF8') else
                'image/webp' if raw.startswith(b'RIFF') and raw[8:12] == b'WEBP' else 'image/png')
    return f'data:{mime};base64,' + base64.b64encode(raw).decode('ascii')


def openai_messages(messages):
    result = []
    for source in messages:
        message = dict(source)
        images = message.pop('images', None)
        if images:
            content = message.get('content') or ''
            parts = list(content) if isinstance(content, list) else [{'type': 'text', 'text': content}]
            parts.extend({'type': 'image_url', 'image_url': {'url': _image_url(image)}} for image in images)
            message['content'] = parts
        result.append(message)
    return result


class LLMClient:
    """Ollama / OpenAI 兼容端点客户端。

    超时策略：**本地 Ollama（loopback、无 /v1）不设任何传输超时**——模型冷加载
    可能要数分钟，由调用方自行取消；**远端 API 才使用 timeout/retry_budget**。
    """

    def __init__(self, host, *, token=None, timeout=300, max_retries=2,
                 retry_budget=300, cancelled=None):
        import httpx
        if (not math.isfinite(timeout) or timeout <= 0 or
                not math.isfinite(retry_budget) or retry_budget <= 0 or
                type(max_retries) is not int or max_retries < 0):
            raise ValueError('LLM timeout/retry_budget must be positive; max_retries must be a nonnegative integer')
        self._timeout = timeout
        self._retry_budget = retry_budget
        self._cancelled = cancelled or (lambda: False)
        self._deadline = None
        self._response_headers = {}
        base, compatible, native_candidate = endpoint(host)
        self.native = False
        self.available = []
        self._think_supported = True
        self._client = None
        self._retry_attempts = max_retries + 1
        token = (os.environ.get('OLLAMA_API_KEY', '') if token is None else token).strip()
        headers = {'Authorization': f'Bearer {token}'} if token else {}
        if native_candidate:
            # 本地 Ollama：探测不设超时（加载大模型时 /api/tags 也可能排队）。
            # No redirects: a loopback URL must not grant remote unload authority.
            with httpx.Client(timeout=None, follow_redirects=False, headers=headers) as probe:
                response = probe.get(base + '/api/tags')
            if response.status_code not in (404, 405):
                response.raise_for_status()  # Auth/timeouts/5xx are not protocol mismatches.
                try:
                    data = response.json()
                except ValueError:
                    data = None
                models = data.get('models') if isinstance(data, dict) else None
                if isinstance(models, list) and all(isinstance(m, dict) and isinstance(m.get('model') or m.get('name'), str) for m in models):
                    import ollama
                    self.native = True
                    self._timeout = None            # 本地 Ollama：不做传输超时
                    self.available = [m.get('model') or m['name'] for m in models]
                    # Explicit headers also override the SDK's environment fallback
                    # when a draft form intentionally supplies an empty token.
                    self._client = ollama.Client(host=base, headers={'Authorization': headers.get('Authorization', 'Bearer unused')},
                                                 follow_redirects=False, timeout=None,
                                                 event_hooks={'request': [self._request_timeout],
                                                              'response': [self._remember_headers]})
        self.protocol = 'ollama' if self.native else 'openai'
        if not self.native:
            from openai import OpenAI
            self._client = OpenAI(base_url=compatible, api_key=token or 'unused',
                                  http_client=httpx.Client(follow_redirects=False,
                                      event_hooks={'request': [self._request_timeout],
                                                   'response': [self._remember_headers]}), timeout=timeout, max_retries=0)
        self.base_url = base if self.native else compatible
        logger.info('LLM 接口 protocol=%s endpoint=%s local_unload=%s', self.protocol, self.base_url, self.native, extra={'layer': 'ENGINES', 'component': 'LLMClient'})

    def prepare(self, model, *, embedding=False):
        if not self.native:
            # Gateways may route aliases (e.g. auto) not exposed by /models.
            # Validate at actual inference; do not send billable warmup requests.
            return
        if not any(name == model or name == model + ':latest' for name in self.available):
            raise RuntimeError(f'Ollama 模型 {model!r} 不存在；可用模型: {self.available}')
        if embedding:
            self.embed(model, ['warmup'])
        else:
            self.chat(model, [{'role': 'user', 'content': 'hi'}], options={'num_predict': 1}, think=False)

    def _check_cancelled(self):
        if self._cancelled():
            raise RuntimeError('LLM request cancelled')

    def _remember_headers(self, response):
        # Ollama's ResponseError drops HTTP headers; retain only the retry hint.
        self._response_headers = {'retry-after': response.headers.get('retry-after')}

    def _request_timeout(self, request):
        """Clamp SDK transport timeouts to the remaining operation budget（本地 Ollama 不设）。"""
        self._check_cancelled()
        if self._timeout is None:
            return
        if self._deadline is not None:
            remaining = self._deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError('LLM retry budget exhausted')
            request.extensions['timeout'] = {
                key: min(value, remaining) if value is not None else remaining
                for key, value in request.extensions.get('timeout', {
                    key: self._timeout for key in ('connect', 'read', 'write', 'pool')}).items()}

    @staticmethod
    def _retryable(error):
        import httpx
        from openai import APIConnectionError, APITimeoutError
        status = getattr(error, 'status_code', None)
        if status is None:
            status = getattr(getattr(error, 'response', None), 'status_code', None)
        if status is not None:
            return status in (408, 409, 429, 500, 502, 503, 504)
        return isinstance(error, (httpx.TransportError, APIConnectionError, APITimeoutError, ConnectionError))

    @staticmethod
    def _retry_after(error, headers=None):
        headers = headers or getattr(getattr(error, 'response', None), 'headers', {})
        value = headers.get('retry-after')
        if value is None:
            return 0.0
        try:
            seconds = float(value)
        except (TypeError, ValueError):
            try:
                seconds = parsedate_to_datetime(value).timestamp() - time.time()
            except (TypeError, ValueError, OverflowError):
                return 0.0
        return max(0.0, seconds) if math.isfinite(seconds) else 0.0

    def _wait_retry(self, seconds):
        end = time.monotonic() + seconds
        while True:
            self._check_cancelled()
            remaining = end - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(min(0.1, remaining))

    def _call(self, operation, *, stream=False, negotiate=None):
        """Retry only before a stream is handed to its consumer; never replay output."""
        # 本地 Ollama：不设执行预算（模型冷加载/长生成可无限等待，取消由取消探针负责）。
        self._deadline = None if self._timeout is None else time.monotonic() + self._retry_budget
        try:
            for attempt in range(self._retry_attempts):
                while True:
                    self._check_cancelled()
                    if self._deadline is not None and time.monotonic() >= self._deadline:
                        raise TimeoutError('LLM retry budget exhausted')
                    response = None
                    self._response_headers = {}
                    try:
                        response = operation()
                        if stream:
                            iterator = iter(response)
                            first = next(iterator, None)  # Ollama sends the request lazily.
                            if self._deadline is not None and time.monotonic() >= self._deadline:
                                raise TimeoutError('LLM retry budget exhausted')
                            return self._stream_response(response, iterator, first)
                        if self._deadline is not None and time.monotonic() >= self._deadline:
                            raise TimeoutError('LLM retry budget exhausted')
                        return response
                    except Exception as error:
                        if response is not None and stream:
                            response.close()
                        if negotiate is not None and negotiate(error):
                            continue
                        if not self._retryable(error) or attempt + 1 >= self._retry_attempts:
                            raise
                        ceiling = min(30.0, 2.0 * (2 ** min(attempt, 10)))
                        delay = max(random.uniform(ceiling / 2, ceiling),
                                    self._retry_after(error, self._response_headers))
                        if self._deadline is not None and delay >= self._deadline - time.monotonic():
                            raise  # Preserve the upstream error when its requested wait exceeds budget.
                        status = getattr(error, 'status_code', None)
                        if status is None:
                            status = getattr(getattr(error, 'response', None), 'status_code', None)
                        logger.warning('LLM 重试 protocol=%s next_attempt=%s/%s reason=%s status=%s wait=%.2fs', self.protocol, attempt + 2, self._retry_attempts, type(error).__name__, status, delay, extra={'layer': 'ENGINES', 'component': 'LLMClient'})
                        self._wait_retry(delay)
                        break
        finally:
            self._deadline = None

    def _stream_response(self, response, iterator, first):
        try:
            if first is not None:
                self._check_cancelled()
                yield first
            for chunk in iterator:
                self._check_cancelled()
                yield chunk
        finally:
            response.close()

    def _native_call(self, method, *, think=None, **kwargs):
        enabled = bool(think and self._think_supported)
        def negotiate(error):
            nonlocal enabled
            if enabled and 'does not support thinking' in str(error).lower():
                self._think_supported = False
                enabled = False
                return True
            return False
        def operation():
            return method(**kwargs, **({'think': enabled} if think is not None else {}))
        return self._call(operation, stream=kwargs.get('stream', False), negotiate=negotiate)

    def chat(self, model, messages, *, options=None, think=True, stream=False):
        options = options or {}
        if self.native:
            messages = [
                {**message, 'images': [
                    base64.b64decode(image, validate=True)
                    if isinstance(image, str) and not image.lower().startswith(('http://', 'https://', 'data:'))
                    else image
                    for image in message['images']
                ]} if message.get('images') else message for message in messages
            ]
            response = self._native_call(self._client.chat, model=model, messages=messages,
                                         options=options, think=think, stream=stream)
            if not stream:
                return response.message.content or ''
            def chunks():
                try:
                    for chunk in response:
                        yield chunk.message.content or ''
                finally:
                    response.close()
            return chunks()
        params = {key: options[key] for key in ('temperature', 'top_p') if key in options}
        if options.get('num_predict', 0) > 0:
            params['max_tokens'] = options['num_predict']
        response = self._call(lambda: self._client.chat.completions.create(
            model=model, messages=openai_messages(messages), stream=stream, **params), stream=stream)
        if not stream:
            return response.choices[0].message.content or ''
        def chunks():
            try:
                for chunk in response:
                    if chunk.choices:
                        yield chunk.choices[0].delta.content or ''
            finally:
                response.close()
        return chunks()

    def embed(self, model, texts):
        if self.native:
            return self._native_call(self._client.embed, model=model, input=texts).embeddings
        response = self._call(lambda: self._client.embeddings.create(model=model, input=texts, encoding_format='float'))
        return [item.embedding for item in sorted(response.data, key=lambda item: item.index)]

    def list_models(self):
        return list(self.available) if self.native else [item.id for item in self._call(self._client.models.list)]

    def disconnect(self):
        """Close HTTP resources without unloading a model (read-only probes)."""
        self._client.close()

    def unload(self, model=None, *, timeout=30):
        if not self.native:
            return
        try:
            names = [model] if model else [m.model for m in self._client.ps().models if m.model]
            for name in names:
                self._client.generate(model=name, prompt='', keep_alive=0)
            # 本地 Ollama：仅等待模型真正从 ps 消失（无超时；调用取消时正常退出）。
            while True:
                self._check_cancelled()
                running = [m.model for m in self._client.ps().models if m.model]
                if not any(name == candidate or name.startswith(candidate.split(':')[0] + ':')
                           for name in running for candidate in names):
                    return
                time.sleep(0.5)
        except Exception as error:
            logger.warning('Ollama 卸载失败 type=%s status=%s', type(error).__name__, getattr(error, 'status_code', None), extra={'layer': 'ENGINES', 'component': 'LLMClient'})

    def close(self, model):
        try:
            self.unload(model)
        finally:
            self.disconnect()
