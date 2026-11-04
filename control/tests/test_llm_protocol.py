"""Routing boundaries and real SDK/worker contracts for both protocols."""
import base64
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

from domains.engines.llm.client import endpoint, LLMClient
from domains.engines.execution.worker_client import WorkerSession
from domains.engines.environments.profiles import ROOT, python_for, EnvironmentUnavailable


class ProtocolRoutingTests(unittest.TestCase):
    def test_only_loopback_without_v1_is_a_native_candidate(self):
        for host in ('localhost', '127.0.0.1', '[::1]'):
            self.assertTrue(endpoint(f'http://{host}:11434')[2])
            base, compatible, native = endpoint(f'http://{host}:11434/v1/')
            self.assertFalse(native)
            self.assertEqual(base, compatible)
        for host in ('debian.lan', '192.168.1.2', '10.0.0.2', '172.16.0.1', 'ollama.com', 'localhost.example.com'):
            base, compatible, native = endpoint(f'http://{host}:8056')
            self.assertFalse(native)
            self.assertEqual(compatible, base + '/v1')
        self.assertEqual(endpoint('https://example.com/gateway/v1/')[1], 'https://example.com/gateway/v1')
        for host in ('ftp://localhost', 'http://user:secret@localhost', 'http://localhost?token=secret'):
            with self.assertRaises(ValueError): endpoint(host)

    def test_remote_never_probes_or_unloads_native_and_embeddings_keep_input_order(self):
        import httpx
        seen = []
        def respond(request):
            seen.append(request.url.path)
            self.assertEqual(request.headers['authorization'], 'Bearer fixture-token')
            body = json.loads(request.content)
            if request.url.path == '/v1/chat/completions':
                self.assertNotIn('think', body)
                self.assertNotIn('options', body)
                self.assertEqual(body['max_tokens'], 12)
                return httpx.Response(200, json={'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'ok'}}]})
            if request.url.path == '/v1/embeddings':
                return httpx.Response(200, json={'data': [{'index': 1, 'embedding': [2.]}, {'index': 0, 'embedding': [1.]}]})
            raise AssertionError(request.url.path)
        original = httpx.Client
        class Client(original):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs, transport=httpx.MockTransport(respond))
        with patch.dict('os.environ', {'OLLAMA_API_KEY': 'fixture-token'}), patch('httpx.Client', Client):
            adapter = LLMClient('http://debian.lan:8056/v1')
            self.assertEqual(adapter.protocol, 'openai')
            adapter.prepare('auto')  # No model-list restriction or paid warmup.
            self.assertEqual(adapter.chat('auto', [{'role': 'user', 'content': 'hello'}], options={'num_predict': 12, 'num_ctx': 2000}), 'ok')
            self.assertEqual(adapter.embed('fixture', ['a', 'b']), [[1.], [2.]])
            adapter.unload()
            adapter.close('auto')
        self.assertEqual(seen, ['/v1/chat/completions', '/v1/embeddings'])

    def test_probe_auth_errors_never_switch_protocol(self):
        import httpx
        original = httpx.Client
        for status in (401, 403, 500, 302):
            seen = []
            def respond(request):
                seen.append(request.url.path)
                return httpx.Response(status, json={'error': 'fixture'})
            class Client(original):
                def __init__(self, *args, **kwargs):
                    super().__init__(*args, **kwargs, transport=httpx.MockTransport(respond))
            with patch('httpx.Client', Client):
                with self.assertRaises(httpx.HTTPStatusError):
                    LLMClient('http://127.0.0.1:1234')
            self.assertEqual(seen, ['/api/tags'])


class OpenAIWorkerTests(unittest.TestCase):
    def test_chat_stream_vision_embedding_and_local_gateway_fallback_without_unload(self):
        try: python_for('hf4-media')
        except EnvironmentUnavailable: self.skipTest('requires the prepared hf4-media environment')
        token = 'test-only-openai-token'
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def handle_request(self):
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))) or b'{}')
                authorized = self.headers.get('Authorization') == 'Bearer ' + token
                seen.append((self.path, body, authorized))
                status, value = 200, {}
                if not authorized: status, value = 401, {'error': 'authentication required'}
                elif self.path == '/api/tags': status, value = 404, {'error': 'not native Ollama'}
                elif self.path == '/v1/chat/completions':
                    if body.get('stream'):
                        self.send_response(200)
                        self.send_header('Content-Type', 'text/event-stream')
                        self.end_headers()
                        for part in ('stream ', 'reply'):
                            chunk = {'id': 'fixture', 'object': 'chat.completion.chunk', 'created': 0, 'model': 'auto', 'choices': [{'index': 0, 'delta': {'content': part}}]}
                            self.wfile.write(('data: ' + json.dumps(chunk) + '\n\n').encode())
                        self.wfile.write(b'data: [DONE]\n\n')
                        return
                    value = {'id': 'fixture', 'object': 'chat.completion', 'created': 0, 'model': 'auto', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'compatible reply'}, 'finish_reason': 'stop'}]}
                elif self.path == '/v1/embeddings':
                    value = {'object': 'list', 'model': 'fixture', 'data': [{'object': 'embedding', 'index': i, 'embedding': [3., 4.]} for i, _ in enumerate(body['input'])]}
                else: status, value = 404, {'error': 'unexpected endpoint'}
                raw = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)
            do_GET = handle_request
            do_POST = handle_request
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
                for suffix in ('/v1', ''):
                    host = f'http://127.0.0.1:{server.server_port}' + suffix
                    settings = {'ollama_host': host}
                    runtime = {'ollama_token': token, 'models_dir': temporary}
                    events = []
                    with WorkerSession('hf4-media', cpu_only=True, runtime_settings=runtime, on_event=events.append) as worker:
                        opened = worker.request('open', engine='LLMGeneralEngine', init={'model': 'auto'}, settings=settings)
                        self.assertEqual(opened['device'], 'openai')
                        image = base64.b64encode(b'\x89PNG\r\n\x1a\nfixture').decode()
                        self.assertEqual(worker.request('infer', kwargs={'prompt': 'test', 'images': [image], 'num_predict': 12}), 'compatible reply')
                        self.assertEqual(worker.request('infer', kwargs={'prompt': 'test', 'stream': True}), ['stream ', 'reply'])
                        worker.finish()
                    with WorkerSession('hf4-media', cpu_only=True, runtime_settings=runtime, on_event=events.append) as worker:
                        worker.request('open', engine='EmbeddingEngine', init={'model': 'fixture'}, settings=settings)
                        result = worker.request('infer', kwargs={'texts': ['a', 'b']})
                        self.assertEqual(result['$engine_data'], 'numpy')
                        Path(result['path']).unlink()
                        worker.finish()
                    self.assertNotIn(token, str(events))
            self.assertTrue(all(authorized for _, _, authorized in seen))
            self.assertEqual([path for path, _, _ in seen].count('/api/tags'), 2)
            self.assertFalse(any(path in ('/api/generate', '/api/ps', '/api/chat', '/api/embed') for path, _, _ in seen))
            vision = next(body for path, body, _ in seen if path == '/v1/chat/completions' and not body.get('stream'))
            self.assertEqual(vision['messages'][-1]['content'][1]['type'], 'image_url')
            self.assertTrue(vision['messages'][-1]['content'][1]['image_url']['url'].startswith('data:image/png;base64,'))
            self.assertEqual(vision['max_tokens'], 12)
            self.assertNotIn('think', vision)
            self.assertNotIn('num_ctx', vision)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__': unittest.main()
