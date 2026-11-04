"""Secret registration, storage retrieval and real authenticated worker HTTP requests."""
import asyncio
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock

from domains.engines.schema import EngineSettings
from domains.engines.control.settings_registration import _model_fields
from domains.engines.config.runtime_settings import worker_environment
from domains.engines.control.domain import EngineDomain
from domains.engines.execution.worker_client import WorkerSession
from domains.engines.environments.profiles import ROOT, python_for, EnvironmentUnavailable


class OllamaTokenTests(unittest.TestCase):
    def test_secret_registration_and_precedence(self):
        field = next(f for f in _model_fields(EngineSettings) if f['name'] == 'ollama_token')
        self.assertTrue(field['secret'])
        self.assertEqual(field['default'], '')
        inherited = {'OLLAMA_API_KEY': 'environment-fixture'}
        self.assertEqual(worker_environment({'ollama_token': ' setting-fixture '}, inherited, ROOT)['OLLAMA_API_KEY'], 'setting-fixture')
        self.assertEqual(worker_environment({}, inherited, ROOT)['OLLAMA_API_KEY'], 'environment-fixture')
        self.assertNotIn('OLLAMA_API_KEY', worker_environment({}, {}, ROOT))
        self.assertEqual(inherited, {'OLLAMA_API_KEY': 'environment-fixture'})
        for token in ('private-fixture\nheader', 'private-fixture\rheader', 'private-fixture\0header'):
            with self.assertRaises(ValueError) as caught:
                worker_environment({'ollama_token': token}, {}, ROOT)
            self.assertNotIn('private-fixture', str(caught.exception))

    def test_saved_setting_reaches_real_chat_and_embedding_http_requests(self):
        try:
            python_for('hf4-media')
        except EnvironmentUnavailable:
            self.skipTest('requires the prepared hf4-media environment')
        token = 'test-only-ollama-token'
        requests = []
        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args): pass
            def handle_request(self):
                size = int(self.headers.get('Content-Length', '0'))
                body = json.loads(self.rfile.read(size)) if size else {}
                authorized = self.headers.get('Authorization') == 'Bearer ' + token
                requests.append((self.path, authorized))
                if not authorized:
                    status, value = 401, {'error': 'authentication required'}
                else:
                    status = 200
                    if self.path == '/api/tags': value = {'models': [{'model': 'fixture:latest'}]}
                    elif self.path == '/api/chat': value = {'model': 'fixture:latest', 'message': {'role': 'assistant', 'content': 'authenticated reply'}, 'done': True}
                    elif self.path == '/api/embed': value = {'model': 'fixture:latest', 'embeddings': [[3., 4.] for _ in body['input']]}
                    elif self.path == '/api/generate': value = {'model': 'fixture:latest', 'response': '', 'done': True}
                    elif self.path == '/api/ps': value = {'models': []}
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
        parent = os.environ.get('OLLAMA_API_KEY')
        try:
            with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
                snapshot = {'ollama_token': token, 'ollama_host': f'http://127.0.0.1:{server.server_port}', 'models_dir': temporary}
                # Use the production storage-read path; never put the fixture in live settings.
                domain = EngineDomain.__new__(EngineDomain)
                domain.settings_locations = {'general': {'domain': 'web', 'category': 'settings', 'record_id': 'fixture'}}
                class Sdk: pass
                domain.sdk = Sdk()
                domain.sdk.storage_query_async = AsyncMock(return_value={'items': [{'data': snapshot}]})
                runtime_settings = asyncio.run(domain.settings('general'))
                llm_settings = asyncio.run(domain.llm_settings())
                self.assertNotIn('ollama_token', llm_settings)
                events = []
                for engine in ('LLMBaseEngine', 'EmbeddingEngine'):
                    with WorkerSession('hf4-media', cpu_only=True, runtime_settings=runtime_settings, on_event=events.append) as worker:
                        worker.request('open', engine=engine, init={'model': 'fixture:latest'}, settings=llm_settings)
                        if engine == 'LLMBaseEngine':
                            self.assertEqual(worker.request('infer', kwargs={'messages': [{'role': 'user', 'content': 'test'}]}), 'authenticated reply')
                        else:
                            result = worker.request('infer', kwargs={'texts': ['test']})
                            self.assertEqual(result['$engine_data'], 'numpy')
                            Path(result['path']).unlink()
                        worker.finish()
                self.assertNotIn(token, str(events))
                self.assertEqual(os.environ.get('OLLAMA_API_KEY'), parent)
                self.assertTrue(requests)
                self.assertTrue(all(authorized for _, authorized in requests))
                self.assertEqual({path for path, _ in requests}, {'/api/tags', '/api/chat', '/api/embed', '/api/generate', '/api/ps'})
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)


if __name__ == '__main__': unittest.main()
