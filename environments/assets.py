"""Prepare the external media executables required by a locked engine project."""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import urllib.request
import zipfile


def prepare_ffmpeg(spec, cache, *, cancelled=lambda: False, emit=print):
    names = ['ffmpeg.exe', 'ffprobe.exe'] if os.name == 'nt' else ['ffmpeg', 'ffprobe']
    existing = [shutil.which(name) for name in names]
    if all(existing):
        return list(dict.fromkeys(str(Path(path).parent) for path in existing))
    if spec is None:
        raise RuntimeError('当前平台项目未声明 FFmpeg/FFprobe 安装来源')
    expected = spec['sha256']
    destination = Path(cache) / expected
    binary_dir = destination / 'bin'
    if not all((binary_dir / name).is_file() for name in names):
        destination.mkdir(parents=True, exist_ok=True)
        archive = destination / ('ffmpeg.zip' if spec['url'].endswith('.zip') else 'ffmpeg.tar.xz')
        part = archive.with_suffix(archive.suffix + '.part')
        if not archive.exists():
            emit('自动下载 FFmpeg 与 FFprobe，按平台清单校验 SHA-256')
            request = urllib.request.Request(spec['url'], headers={'User-Agent': 'atelier-engine-environments'})
            digest = hashlib.sha256()
            with urllib.request.urlopen(request, timeout=30) as response, part.open('wb') as output:
                while chunk := response.read(1024 * 1024):
                    if cancelled():
                        raise RuntimeError('FFmpeg 下载已取消')
                    digest.update(chunk); output.write(chunk)
            if digest.hexdigest() != expected:
                raise RuntimeError('FFmpeg 归档 SHA-256 校验失败；拒绝使用')
            os.replace(part, archive)
        with archive.open('rb') as source:
            if hashlib.file_digest(source, 'sha256').hexdigest() != expected:
                raise RuntimeError('FFmpeg 缓存归档 SHA-256 校验失败')
        binary_dir.mkdir(exist_ok=True)
        # Extract only the expected executable basenames; no archive paths are trusted.
        if zipfile.is_zipfile(archive):
            with zipfile.ZipFile(archive) as bundle:
                for name in names:
                    matches = [item for item in bundle.infolist() if Path(item.filename).name == name and not item.is_dir()]
                    if len(matches) != 1:
                        raise RuntimeError(f'FFmpeg 归档缺少唯一的 {name}')
                    with bundle.open(matches[0]) as source, (binary_dir / name).open('wb') as output:
                        shutil.copyfileobj(source, output)
        else:
            with tarfile.open(archive, 'r:*') as bundle:
                for name in names:
                    matches = [item for item in bundle.getmembers() if Path(item.name).name == name and item.isfile()]
                    if len(matches) != 1:
                        raise RuntimeError(f'FFmpeg 归档缺少唯一的 {name}')
                    with bundle.extractfile(matches[0]) as source, (binary_dir / name).open('wb') as output:
                        shutil.copyfileobj(source, output)
                    (binary_dir / name).chmod(0o755)
        emit(f'FFmpeg 与 FFprobe 已准备: {binary_dir}')
    for name in names:
        result = subprocess.run([str(binary_dir / name), '-version'], capture_output=True, timeout=20)
        if result.returncode:
            raise RuntimeError(f'{name} 启动检查失败')
    return [str(binary_dir)]
