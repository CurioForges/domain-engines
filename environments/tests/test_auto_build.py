"""Exercise real locked installs, worker isolation, concurrency and failures."""
import concurrent.futures
import ctypes
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import patch
import zipfile

from domains.engines.environments import build_envs as builder
from domains.engines.environments import profiles
from domains.engines.execution.worker_client import WorkerSession

ASSEMBLY = profiles.ROOT
PYTHON_VERSION = '3.11.15'


class AutoBuildTests(unittest.TestCase):
    def setUp(self):
        if shutil.which('uv') is None:
            self.skipTest('uv required for installer integration coverage')
        self.temp = tempfile.TemporaryDirectory(dir=ASSEMBLY / 'tmp')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.projects = self.root / 'environments'
        self.project = self.projects / 'speech' / profiles.platform_tag()
        self.project.mkdir(parents=True)
        self.venvs = self.root / '.venvs'
        self.registry = self.venvs / 'engine-environments.json'
        self.patches = [patch.object(profiles, 'ROOT', self.root),
            patch.object(profiles, 'PROJECTS', self.projects),
            patch.object(builder, 'ROOT', self.root), patch.object(builder, 'VENVS', self.venvs),
            patch.object(builder, 'REGISTRY', self.registry)]
        for item in self.patches:
            item.start(); self.addCleanup(item.stop)
        self.logs = []
        wheel = self.root / 'fixture' / 'engine_build_fixture-1.0-py3-none-any.whl'
        wheel.parent.mkdir()
        with zipfile.ZipFile(wheel, 'w') as archive:
            files = {'engine_build_fixture.py': 'VALUE = "installed-in-child"\n',
                'engine_build_fixture-1.0.dist-info/METADATA': 'Metadata-Version: 2.1\nName: engine-build-fixture\nVersion: 1.0\n',
                'engine_build_fixture-1.0.dist-info/WHEEL': 'Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n'}
            files['engine_build_fixture-1.0.dist-info/RECORD'] = ''.join(name+',,\n' for name in files)
            for name, value in files.items(): archive.writestr(name, value)
        self.write_project(['engine-build-fixture==1.0'], {'engine-build-fixture': wheel})
        self.lock()

    def write_project(self, dependencies, sources):
        text = ('[project]\nname="engine-test-environment"\nversion="0.1.0"\n'
                f'requires-python="=={PYTHON_VERSION}"\ndependencies={json.dumps(dependencies)}\n'
                '[tool.uv]\npackage=false\n[tool.uv.sources]\n')
        for name, path in sources.items():
            relative = os.path.relpath(path, self.project).replace('\\', '/')
            text += f'{json.dumps(name)}={{path={json.dumps(relative)}}}\n'
        text += f'[tool.atelier.environment]\nplatform={json.dumps(profiles.platform_tag())}\n'
        (self.project / 'pyproject.toml').write_text(text)
        (self.project / '.python-version').write_text(PYTHON_VERSION+'\n')

    def lock(self):
        environment = {**os.environ, 'UV_CACHE_DIR':str(ASSEMBLY/'.venvs/.test-lock-cache'),
            'UV_PYTHON_INSTALL_DIR':str(builder.PYTHON_INSTALLS), 'UV_PYTHON_DOWNLOADS':'automatic',
            'TMP':str(self.root),'TEMP':str(self.root),'TMPDIR':str(self.root)}
        result = subprocess.run(['uv','lock','--project',str(self.project),'--python',PYTHON_VERSION,
            '--managed-python'], env=environment, capture_output=True, text=True, encoding='utf-8', errors='replace')
        self.assertEqual(result.returncode,0,result.stdout+result.stderr)

    def test_cold_concurrent_calls_install_once_and_reuse_isolated_interpreter(self):
        original_lock = (self.project/'uv.lock').read_bytes()
        barrier = threading.Barrier(4)
        def resolve():
            barrier.wait(); return profiles.ensure_python('speech',emit=self.logs.append)
        with patch.object(builder,'build',wraps=builder.build) as install:
            with concurrent.futures.ThreadPoolExecutor(4) as pool:
                interpreters=list(pool.map(lambda _:resolve(),range(4)))
            self.assertEqual(install.call_count,1)
            self.assertEqual(profiles.ensure_python('speech'),interpreters[0])
            self.assertEqual(install.call_count,1)
        self.assertEqual(len(set(interpreters)),1)
        value,prefix,version=json.loads(subprocess.check_output([str(interpreters[0]),'-c',
            'import engine_build_fixture,sys,json,platform; print(json.dumps([engine_build_fixture.VALUE,sys.prefix,platform.python_version()]))'],text=True))
        self.assertEqual(value,'installed-in-child')
        self.assertNotEqual(Path(prefix),Path(os.sys.prefix))
        self.assertEqual(Path(prefix),interpreters[0].parent.parent)
        self.assertEqual(version,PYTHON_VERSION)
        self.assertEqual((self.project/'uv.lock').read_bytes(),original_lock)
        self.assertFalse((Path(prefix)/'.atelier-building').exists())

    def test_stale_lock_fails_without_changing_registry_or_published_environment(self):
        old=profiles.ensure_python('speech',emit=self.logs.append)
        original=self.registry.read_bytes(); project=(self.project/'pyproject.toml').read_bytes()
        with (self.project/'pyproject.toml').open('a') as out: out.write('\n[dependency-groups]\ntest=["numpy==1.26.4"]\n')
        with self.assertRaisesRegex(RuntimeError,'环境构建失败'):
            builder.build('speech',force=True,emit=self.logs.append)
        self.assertEqual(self.registry.read_bytes(),original)
        self.assertTrue(old.is_file())
        (self.project/'pyproject.toml').write_bytes(project)
        self.assertEqual(profiles.python_for('speech'),old)

    def test_project_update_builds_a_new_version_and_preserves_old(self):
        old=profiles.ensure_python('speech',emit=self.logs.append)
        with (self.project/'pyproject.toml').open('a') as out: out.write('\n[tool.atelier.test]\nrevision=2\n')
        new=profiles.ensure_python('speech',emit=self.logs.append)
        self.assertNotEqual(new,old); self.assertTrue(old.is_file()); self.assertTrue(new.is_file())

    def test_read_only_lookup_never_builds(self):
        with patch.object(builder,'build') as install:
            with self.assertRaises(profiles.EnvironmentUnavailable): profiles.python_for('speech')
            install.assert_not_called()

    def test_bad_registry_unknown_profile_and_missing_platform_never_install(self):
        self.venvs.mkdir(); self.registry.write_text('broken-json')
        with patch.object(builder,'build') as install:
            with self.assertRaises(json.JSONDecodeError): profiles.ensure_python('speech')
            with self.assertRaises(ValueError): profiles.ensure_python('unknown')
            with patch.object(profiles,'platform_tag',return_value='other-platform'):
                with self.assertRaisesRegex(RuntimeError,'平台项目尚未发布'): profiles.ensure_python('speech')
            install.assert_not_called()

    def test_worker_build_failure_is_reported_before_creating_transport(self):
        with patch.object(builder,'build',side_effect=RuntimeError('installer diagnostic')) as install:
            with patch('domains.engines.execution.worker_client.socket.socketpair') as sockets:
                with self.assertRaisesRegex(RuntimeError,'installer diagnostic'): WorkerSession('speech')
                install.assert_called_once(); sockets.assert_not_called()

    def test_cancellation_stops_a_running_installer(self):
        cancelled=threading.Event(); timer=threading.Timer(0.3,cancelled.set); timer.start()
        self.addCleanup(timer.cancel)
        with self.assertRaisesRegex(RuntimeError,'构建已取消'):
            builder._run([os.sys.executable,'-c','import time;time.sleep(30)'],self.logs.append,cancelled=cancelled.is_set)
        self.assertFalse(self.registry.exists())

    def test_cancelled_request_does_not_trigger_install(self):
        with patch.object(builder,'build') as install:
            with self.assertRaisesRegex(RuntimeError,'准备已取消'): profiles.ensure_python('speech',cancelled=lambda:True)
            install.assert_not_called()

    def test_real_worker_cold_builds_and_returns_media_metadata(self):
        wheel=ASSEMBLY/'sdk/atelier_sdk-0.1.15-py3-none-any.whl'
        self.assertTrue(wheel.is_file(),'the distributable assembly must include atelier-sdk')
        self.write_project(['atelier-sdk==0.1.15','huggingface-hub==1.33.0'],{'atelier-sdk':wheel}); self.lock()
        events=[]
        def observe(event):
            events.append(event)
            if event['event']=='log':self.logs.append(event['record']['message'])
        with WorkerSession('speech',cpu_only=True,on_event=observe) as worker:
            python=profiles.python_for('speech')
            try: identity=worker.request('identity')
            except Exception as error:
                worker.process.wait(timeout=5)
                for pump in worker._pumps: pump.join(timeout=2)
                raise RuntimeError('\n'.join(self.logs)) from error
            self.assertEqual(Path(identity['python_executable']),python)
            self.assertEqual(identity['pid'],worker.worker_pid)
            self.assertNotEqual(identity['pid'],os.getpid())
            self.assertNotEqual(Path(identity['python_prefix']),Path(os.sys.prefix))
            if shutil.which('ffprobe'):
                source=self.root/'image.bmp'; pixels=bytes([0,0,255])*80*48
                source.write_bytes(b'BM'+struct.pack('<IHHI',54+len(pixels),0,0,54)
                    +struct.pack('<IiiHHIIiiII',40,80,48,1,24,0,len(pixels),0,0,0,0)+pixels)
                self.assertEqual(worker.request('tool',module='worker_tools',operation='media_metadata',
                    kwargs={'path':str(source)}),{'width':80,'height':48})
        self.assertIsNotNone(worker.process.poll())
        build_logs=[event['record'] for event in events if event['event']=='log' and event['record'].get('component')=='speech']
        self.assertTrue(build_logs)
        self.assertTrue(all(not record.get('phase') for record in build_logs))

    @unittest.skipUnless(os.name=='nt','Windows job ownership')
    def test_windows_job_reaps_descendants_after_parent_exits(self):
        from ctypes import wintypes
        from domains.engines.execution.windows_job import WindowsJob
        code=('import subprocess,sys;sys.stdin.readline();p=subprocess.Popen([sys.executable,"-c",'
              '"import time;time.sleep(60)"],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);print(p.pid,flush=True)')
        parent=subprocess.Popen([os.sys.executable,'-c',code],stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
        job=WindowsJob(parent.pid); self.addCleanup(job.close)
        try:
            parent.stdin.write('\n'); parent.stdin.close(); child_pid=int(parent.stdout.readline())
            api=ctypes.WinDLL('kernel32',use_last_error=True)
            api.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]; api.OpenProcess.restype=wintypes.HANDLE
            api.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]; api.CloseHandle.argtypes=[wintypes.HANDLE]
            handle=api.OpenProcess(0x100000,False,child_pid); self.assertTrue(handle)
            try:
                parent.wait(timeout=10); job.close(); self.assertEqual(api.WaitForSingleObject(handle,5000),0)
            finally: api.CloseHandle(handle)
        finally:
            job.close()
            if parent.poll() is None: parent.kill()
            parent.wait(timeout=10); parent.stdout.close()


if __name__=='__main__': unittest.main()
