"""Validate the delivered platform projects and media asset integrity rules."""
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
import threading
import tomllib
import unittest
from unittest.mock import patch
import urllib.request
import zipfile

from domains.engines.environments import profiles
from domains.engines.environments.assets import prepare_ffmpeg


class PlatformProjectTests(unittest.TestCase):
    def test_each_profile_has_two_real_platform_locks_and_a_pinned_python(self):
        for profile in profiles.EXECUTION_PROFILES:
            for tag in ('linux-x86_64','windows-x86_64'):
                project=profiles.PROJECTS/profile/tag
                declaration=tomllib.loads((project/'pyproject.toml').read_text())
                locked=tomllib.loads((project/'uv.lock').read_text())
                version=(project/'.python-version').read_text().strip()
                self.assertEqual(declaration['project']['requires-python'],'=='+version)
                self.assertEqual(locked['requires-python'],'=='+version)
                self.assertEqual(declaration['tool']['atelier']['environment']['platform'],tag)
                self.assertTrue(locked['package'])
                # 锁里任何"本地路径"依赖都必须指向真实存在且哈希匹配的轮子(不再写死某个包)。
                for package in locked['package']:
                    path=(package.get('source') or {}).get('path')
                    if not path or not package.get('wheels'): continue
                    wheel=(project/path).resolve()
                    self.assertTrue(wheel.is_file(), f'{profile}/{tag}: 本地依赖文件不存在 {path}')
                    self.assertEqual('sha256:'+hashlib.sha256(wheel.read_bytes()).hexdigest(),package['wheels'][0]['hash'])
                if tag.startswith('windows'):
                    self.assertFalse(any(p['name']=='nvidia-nccl-cu12' for p in locked['package']))
                    torch=next(p for p in locked['package'] if p['name']=='torch') if profile!='paddle-ocr' else None
                    if torch:self.assertIn('download.pytorch.org',torch['source']['registry'])

    def test_asset_hash_is_checked_and_archive_paths_cannot_escape(self):
        with tempfile.TemporaryDirectory(dir=profiles.ROOT/'tmp') as temporary:
            names=['ffmpeg.exe','ffprobe.exe'] if os.name=='nt' else ['ffmpeg','ffprobe']
            archive=io.BytesIO()
            with zipfile.ZipFile(archive,'w') as bundle:
                for name in names:bundle.writestr('root/bin/'+name,b'fixture executable')
                bundle.writestr('../../unexpected',b'not extracted')
            data=archive.getvalue(); digest=hashlib.sha256(data).hexdigest()
            spec={'url':'https://example.invalid/ffmpeg.zip','sha256':digest}
            with patch('domains.engines.environments.assets.shutil.which',return_value=None), \
                 patch('domains.engines.environments.assets.urllib.request.urlopen',return_value=io.BytesIO(data)) as download, \
                 patch('domains.engines.environments.assets.subprocess.run',return_value=subprocess.CompletedProcess([],0)):
                paths=prepare_ffmpeg(spec,temporary,emit=lambda _:None)
                self.assertTrue(all((Path(paths[0])/name).is_file() for name in names))
                self.assertFalse((Path(temporary)/'unexpected').exists())
                prepare_ffmpeg(spec,temporary,emit=lambda _:None)
                self.assertEqual(download.call_count,1)
            bad={'url':spec['url'],'sha256':'0'*64}
            with patch('domains.engines.environments.assets.shutil.which',return_value=None), \
                 patch('domains.engines.environments.assets.urllib.request.urlopen',return_value=io.BytesIO(data)):
                with self.assertRaisesRegex(RuntimeError,'SHA-256'):prepare_ffmpeg(bad,temporary,emit=lambda _:None)
                self.assertFalse((Path(temporary)/('0'*64)/'bin').exists())


if __name__=='__main__':unittest.main()
