"""Unsaved settings travel through the handler and real isolated worker without fallback."""
import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from types import SimpleNamespace
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch
from uuid import uuid4

from domains.engines.control.domain import EngineDomain
from domains.engines.execution.message_data import EngineData
from domains.engines.environments.profiles import ROOT, python_for, EnvironmentUnavailable
from domains.engines.config.llm_probe import validate_probe


class DraftProbeTests(unittest.TestCase):
    def test_failure_codes_do_not_copy_upstream_error_bodies(self):
        from domains.engines.tools.llm_ops import probe_llm
        for status, code in ((401, 'authentication_failed'), (403, 'authentication_failed'),
                             (404, 'not_found'), (429, 'rate_limited'), (500, 'upstream_error')):
            error = RuntimeError('echo-private-fixture')
            error.status_code = status
            with patch('domains.engines.llm.client.LLMClient', side_effect=error), patch.dict(
                    'sys.modules', {'httpx': SimpleNamespace(TimeoutException=TimeoutError, ConnectError=ConnectionError)}):
                result = probe_llm('http://fixture/v1', 'auto', token='echo-private-fixture')
            self.assertEqual(result['error']['code'], code)
            self.assertNotIn('echo-private-fixture', json.dumps(result))

    def test_validation_requires_explicit_draft_and_never_echoes_secret(self):
        for data in ({}, {'host': 'http://localhost', 'model': ''},
                     {'host': 'http://localhost', 'model': 'auto', 'token': 'secret-fixture\nheader'},
                     {'host': 'http://localhost', 'model': 'auto', 'settings': 'saved'}):
            with self.assertRaises(ValueError) as caught: validate_probe(data)
            self.assertNotIn('secret-fixture', str(caught.exception))
        self.assertEqual(validate_probe({'host': 'http://localhost', 'model': 'auto'})['token'], '')

    def test_handler_draft_auth_inference_models_and_no_stored_config_access(self):
        try: python_for('hf4-media')
        except EnvironmentUnavailable: self.skipTest('requires the prepared hf4-media environment')
        token = 'draft-fixture-secret'
        seen = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def run_request(self):
                body = json.loads(self.rfile.read(int(self.headers.get('Content-Length', '0'))) or b'{}')
                seen.append((self.path, body))
                authorized = self.headers.get('Authorization') == 'Bearer ' + token
                if self.path == '/api/tags':
                    status, value = 200, {'models': [{'model': 'auto'}]}
                elif not authorized:
                    status, value = 401, {'error': {'message': 'upstream echoed ' + token}}
                elif self.path == '/v1/chat/completions' or self.path == '/api/chat':
                    status, value = 200, {'model': 'auto', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': 'OK'}}], 'message': {'role': 'assistant', 'content': 'OK'}, 'done': True}
                elif self.path == '/v1/embeddings':
                    status, value = 200, {'data': [{'index': 0, 'embedding': [1., 2.]}]}
                elif self.path == '/v1/models':
                    status, value = 200, {'data': [{'id': 'auto', 'object': 'model'}]}
                elif self.path == '/api/generate': status, value = 200, {'done': True}
                elif self.path == '/api/ps': status, value = 200, {'models': []}
                else: status, value = 404, {'error': 'unexpected route'}
                raw = json.dumps(value).encode()
                self.send_response(status)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(raw)))
                self.end_headers(); self.wfile.write(raw)
            do_GET = run_request
            do_POST = run_request
        server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True); thread.start()
        async def exercise():
            domain = EngineDomain.__new__(EngineDomain)
            domain.sdk = SimpleNamespace(logger=Mock(), telemetry=Mock())
            domain.ready = True; domain.stopping = False
            domain.active = {}; domain.execution = asyncio.Lock()
            domain.data = EngineData(ROOT/'tmp/probe-test-artifacts')
            domain.settings = AsyncMock(side_effect=AssertionError('draft probe read saved settings'))
            events = []
            domain._worker_event = events.append
            async def call(**data):
                return await domain.probe_llm(SimpleNamespace(data=data, message_id=uuid4().hex, source_domain='web'))
            host = f'http://127.0.0.1:{server.server_port}'
            ok = await call(host=host+'/v1', token=token, model='auto')
            self.assertTrue(ok['ok']); self.assertTrue(ok['inference_tested'])
            self.assertEqual(ok['protocol'], 'openai')
            embeddings = await call(host=host+'/v1', token=token, model='auto', capability='embedding')
            self.assertEqual(embeddings['embedding_dimensions'], 2)
            before = len(seen)
            models = await call(host=host+'/v1', token=token, model='auto', mode='models')
            self.assertTrue(models['ok']); self.assertFalse(models['inference_tested'])
            self.assertTrue(models['model_listed'])
            self.assertEqual([path for path, _ in seen[before:]], ['/v1/models'])
            for suffix in ('/v1', ''):
                # Empty draft must fail even with a valid token in the parent environment.
                missing = await call(host=host+suffix, token='', model='auto')
                self.assertFalse(missing['ok'])
                self.assertEqual(missing['error']['code'], 'authentication_failed')
                self.assertNotIn(token, json.dumps(missing))
            domain.settings.assert_not_awaited()
            self.assertFalse(domain.active)
            self.assertNotIn(token, str(events))
        try:
            with patch.dict('os.environ', {'OLLAMA_API_KEY': token}): asyncio.run(exercise())
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)


if __name__ == '__main__': unittest.main()
