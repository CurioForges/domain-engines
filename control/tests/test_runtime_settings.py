"""Settings declaration and per-worker credential/cache configuration."""
import asyncio
import json
import os
from pathlib import Path
import tempfile
import subprocess
import unittest

from domains.engines.config.runtime_settings import worker_environment
from domains.engines.control.settings_registration import _model_fields, register_settings
from domains.engines.schema import EngineSettings
from domains.engines.execution.worker_client import WorkerSession
from domains.engines.environments.profiles import ROOT, python_for, EnvironmentUnavailable


class RuntimeSettingsTests(unittest.TestCase):
    def test_registered_fields_are_secret_safe_and_have_empty_defaults(self):
        fields={field['name']:field for field in _model_fields(EngineSettings)}
        self.assertTrue(fields['huggingface_token']['secret'])
        self.assertEqual(fields['huggingface_token']['label'],'HUGGINGFACE_TOKEN')
        self.assertEqual(fields['huggingface_token']['default'],'')
        self.assertEqual(fields['models_dir']['label'],'模型权重目录')
        self.assertEqual(fields['models_dir']['default'],'')

    def test_registration_includes_the_new_fields_without_copying_environment_secrets(self):
        class Sdk:
            async def storage_query_async(self,**kwargs): return {'items':[]}
            async def request(self,target,kind,**kwargs):
                self.data=kwargs['data']; return {'data':{'registered':['general','ingest'],'locations':{}}}
        sdk=Sdk(); asyncio.run(register_settings(sdk))
        general=next(section for section in sdk.data['sections'] if section['id']=='general')
        self.assertIn('models_dir',{field['name'] for field in general['fields']})
        self.assertEqual(sdk.data['initial_values']['general']['huggingface_token'],'')

    def test_settings_override_both_token_aliases_and_resolve_model_directory(self):
        inherited={'HUGGINGFACE_TOKEN':'old-fixture','HF_TOKEN':'other-fixture','GCP_MODELS_DIR':'previous'}
        original=dict(inherited)
        output=worker_environment({'huggingface_token':' fixture-only-token ','models_dir':'local weights'},inherited,ROOT)
        self.assertEqual(output['HUGGINGFACE_TOKEN'],'fixture-only-token')
        self.assertEqual(output['HF_TOKEN'],'fixture-only-token')
        self.assertEqual(Path(output['GCP_MODELS_DIR']), (ROOT/'local weights').resolve())
        self.assertEqual(inherited,original)

    def test_empty_settings_keep_environment_fallback_and_default_cache(self):
        for token_key in ('HF_TOKEN','HUGGINGFACE_TOKEN'):
            result=worker_environment({}, {token_key:'fixture-token','GCP_MODELS_DIR':'existing'},ROOT)
            self.assertEqual(result['HF_TOKEN'],'fixture-token')
            self.assertEqual(result['HUGGINGFACE_TOKEN'],'fixture-token')
            self.assertEqual(Path(result['GCP_MODELS_DIR']),(ROOT/'existing').resolve())
        self.assertEqual(Path(worker_environment({}, {},ROOT)['GCP_MODELS_DIR']),(ROOT/'checkpoints').resolve())

    def test_invalid_values_fail_without_echoing_credentials(self):
        for value in ('sensitive-fixture\0suffix','sensitive-fixture\nheader'):
            with self.assertRaises(ValueError) as error:
                worker_environment({'huggingface_token':value},{},ROOT)
            self.assertNotIn('sensitive-fixture',str(error.exception))

    def test_cache_paths_override_inherited_caches_before_library_import(self):
        names = ('HF_HOME', 'HF_HUB_CACHE', 'HUGGINGFACE_HUB_CACHE', 'TRANSFORMERS_CACHE',
                 'HF_ASSETS_CACHE', 'HF_XET_CACHE', 'HF_MODULES_CACHE',
                 'TORCH_HOME', 'PADDLE_PDX_CACHE_HOME', 'PYANNOTE_CACHE', 'NEMO_CACHE_DIR', 'MODELSCOPE_CACHE')
        inherited = {name: 'previous-user-cache' for name in names}
        output = worker_environment({'models_dir': 'weights with spaces'}, inherited, ROOT)
        directory = (ROOT / 'weights with spaces').resolve()
        for name in names:
            self.assertTrue(Path(output[name]).is_relative_to(directory), name)
        for name in names[:4]:
            self.assertEqual(Path(output[name]), directory / 'hf_cache')
        self.assertEqual(Path(output['PYANNOTE_CACHE']), directory / 'hf_cache')
        self.assertEqual(Path(output['NEMO_CACHE_DIR']), directory / 'nemo_cache')
        self.assertEqual(Path(output['MODELSCOPE_CACHE']), directory / 'modelscope' / 'hub')
        self.assertEqual(set(inherited.values()), {'previous-user-cache'})

    def test_real_worker_gets_snapshot_without_mutating_host_or_exposing_token(self):
        try:python_for('hf4-media')
        except EnvironmentUnavailable:self.skipTest('requires the prepared hf4-media environment')
        parent={key:os.environ.get(key) for key in ('HF_TOKEN','HUGGINGFACE_TOKEN','GCP_MODELS_DIR')}
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
            directory=Path(temporary)/'weights with spaces'
            with WorkerSession('hf4-media',cpu_only=True,runtime_settings={
                'huggingface_token':'fixture-token-never-used-for-network','models_dir':str(directory)}) as worker:
                identity=worker.request('identity')
                self.assertTrue(identity['huggingface_token_configured'])
                self.assertTrue(identity['huggingface_token_aliases_match'])
                self.assertEqual(Path(identity['models_dir']),directory.resolve())
                self.assertEqual(Path(identity['huggingface_hub_cache']),directory.resolve()/'hf_cache')
                self.assertEqual(Path(identity['huggingface_home']),directory.resolve()/'hf_cache')
                self.assertNotIn('fixture-token-never-used-for-network',str(identity))
            self.assertEqual(parent,{key:os.environ.get(key) for key in parent})

    def test_real_nemo_download_cache_stays_inside_model_directory(self):
        try:
            python = python_for('speech')
        except EnvironmentUnavailable:
            self.skipTest('requires the prepared speech environment')
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
            environment = dict(os.environ)
            environment.update(worker_environment({'models_dir': temporary}, environment, ROOT))
            code = '''import json
from nemo.utils.data_utils import resolve_cache_dir
from nemo.utils.cloud import maybe_download_from_cloud
cache = resolve_cache_dir()
target = cache / 'fixture' / 'cached.nemo'
target.parent.mkdir(parents=True)
target.write_bytes(b'cache-path-fixture')
result = maybe_download_from_cloud('https://invalid.example/', 'cached.nemo', subfolder='fixture', cache_dir=cache)
assert str(target) == str(result)
print(json.dumps({'cache': str(cache)}))
'''
            result = subprocess.run([str(python), '-c', code], env=environment,
                                    capture_output=True, text=True, check=True, timeout=60)
            resolved = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(Path(resolved['cache']), Path(temporary).resolve()/'nemo_cache')

    def test_real_modelscope_cache_and_session_use_model_directory(self):
        try:
            python = python_for('indextts')
        except EnvironmentUnavailable:
            self.skipTest('requires the prepared indextts environment')
        with tempfile.TemporaryDirectory(dir=ROOT/'tmp') as temporary:
            directory = Path(temporary)/'weights with spaces'
            with WorkerSession('indextts', cpu_only=True, runtime_settings={'models_dir': str(directory)}) as worker:
                identity = worker.request('identity')
                self.assertEqual(Path(identity['modelscope_credential_dir']), directory/'modelscope'/'credentials')
                worker.finish()
            environment = dict(os.environ)
            environment.update(worker_environment({'models_dir': str(directory)}, environment, ROOT))
            code = '''import json, os
from pathlib import Path
from unittest.mock import patch
blocked = Path(os.environ['GCP_MODELS_DIR']).parent / 'blocked-home'
blocked.write_text('home is a file, so creating home/.modelscope must fail')
with patch.object(Path, 'home', return_value=blocked):
    from modelscope.hub.api import ModelScopeConfig
    from modelscope.hub.utils.utils import get_cache_dir
    from domains.engines.config.runtime_settings import initialize_model_libraries
    assert str(ModelScopeConfig.path_credential).startswith(str(blocked))
    initialize_model_libraries()
    session = ModelScopeConfig.get_user_session_id()
    # A secondary process may have freshly imported the SDK with its defaults.
    # The common BaseModel load entry must restore the same owned path.
    ModelScopeConfig.path_credential = str(blocked / 'secondary-process')
    from domains.engines.base import BaseModel
    BaseModel._ensure_model_cache_env()
    assert ModelScopeConfig.get_user_session_id() == session
    target = Path(ModelScopeConfig.path_credential) / ModelScopeConfig.USER_SESSION_ID_FILE_NAME
    assert target.is_file() and len(session) == 32
    print(json.dumps({'credentials': str(target.parent), 'cache': str(get_cache_dir()), 'session_created': True}))
'''
            result = subprocess.run([str(python), '-c', code], env=environment,
                                    cwd=ROOT, capture_output=True, text=True, check=True, timeout=60)
            resolved = json.loads(result.stdout.strip().splitlines()[-1])
            self.assertEqual(Path(resolved['credentials']), directory/'modelscope'/'credentials')
            self.assertEqual(Path(resolved['cache']), directory/'modelscope'/'hub')


if __name__=='__main__':unittest.main()
