"""Read-only single-video source metadata; runs exclusively in a CPU worker."""
from __future__ import annotations
import json
import math
from pathlib import Path
import subprocess
from urllib.parse import urlsplit


def failure(kind, source, code, message):
    return {'ok': False, 'kind': kind, 'source': source, 'error': {'code': code, 'message': message}}


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) and value > 0 else None
    except (ValueError, TypeError):
        return None


def probe_source(source, config=None):
    """Read metadata without downloading media, creating a task, or loading a model."""
    try:
        parsed = urlsplit(source)
    except ValueError:
        return failure('remote', source, 'INVALID_SOURCE', '视频来源地址格式无效')
    if parsed.scheme in ('http', 'https'):
        if not parsed.hostname or parsed.username or parsed.password:
            return failure('remote', source, 'INVALID_SOURCE', '请提供不含账号密码的完整 HTTP(S) 视频地址')
        return remote(source, config or {})
    if parsed.scheme and '://' in source:
        return failure('local', source, 'INVALID_SOURCE', '仅支持 HTTP(S) 单视频地址或服务器本地路径')
    return local(source)


def local(source):
    try:
        path = Path(source).expanduser().resolve(strict=True)
    except (OSError, ValueError, RuntimeError):
        return failure('local', source, 'NOT_FOUND', '服务器上不存在该文件')
    canonical = str(path)
    if not path.is_file():
        return failure('local', canonical, 'NOT_FILE', '来源必须是服务器上的普通视频文件')
    try:
        with path.open('rb'):
            pass
        result = subprocess.run(['ffprobe', '-v', 'error', '-show_format', '-show_streams',
                                 '-of', 'json', canonical], capture_output=True, text=True, timeout=15)
    except PermissionError:
        return failure('local', canonical, 'UNREADABLE', '服务器无法读取该文件')
    except subprocess.TimeoutExpired:
        return failure('local', canonical, 'TIMEOUT', '本地视频元数据探测超时')
    if result.returncode:
        return failure('local', canonical, 'INVALID_MEDIA', '文件无法解析为有效媒体')
    info = json.loads(result.stdout)
    video = next((s for s in info.get('streams', []) if s.get('codec_type') == 'video'
                  and not s.get('disposition', {}).get('attached_pic')), None)
    if video is None:
        return failure('local', canonical, 'NOT_VIDEO', '文件不含可用的视频流')
    fmt = info.get('format', {})
    duration = number(fmt.get('duration')) or number(video.get('duration'))
    if duration is None:
        return failure('local', canonical, 'INVALID_MEDIA', '文件没有可确认的有限视频时长')
    title = fmt.get('tags', {}).get('title')
    return {'ok': True, 'kind': 'local', 'source': canonical, 'title': title or path.name,
            'title_source': 'metadata' if title else 'filename', 'thumbnail': None,
            'duration': duration,
            'video': {'width': number(video.get('width')), 'height': number(video.get('height'))}}


def remote(source, config):
    from domains.engines.config.ingest_config import IngestConfig
    from domains.engines.media.youtube_ingest import YouTubeIngest
    try:
        metadata = YouTubeIngest(IngestConfig(**config)).fetch_metadata(source, probe=True)
    except Exception as error:
        text = str(error).lower()
        if any(s in text for s in ('sign in', 'login', 'log in', 'cookies', 'private video', 'members-only', 'age-restricted')):
            return failure('remote', source, 'AUTH_REQUIRED', '视频需要登录或账号权限，当前采集凭据无法访问')
        if 'unsupported url' in text:
            return failure('remote', source, 'UNSUPPORTED_SOURCE', '该地址不是受支持的单视频来源')
        return failure('remote', source, 'REMOTE_UNAVAILABLE', '无法读取远端视频元数据，请检查地址、网络及视频访问权限')
    raw = metadata.raw
    if raw.get('_type') in ('playlist', 'multi_video') or 'entries' in raw:
        return failure('remote', source, 'NOT_SINGLE_VIDEO', '请提供单个视频地址，不能使用频道或播放列表')
    if raw.get('is_live') or raw.get('live_status') in ('is_live', 'is_upcoming'):
        return failure('remote', source, 'LIVE_SOURCE', '当前不支持直播或尚未开始的视频')
    formats = raw.get('formats') or [raw]
    videos = [f for f in formats if f.get('vcodec') not in ('none', None)
              or number(f.get('width')) or number(f.get('height'))]
    if not videos:
        return failure('remote', source, 'NOT_VIDEO', '未发现可确认的视频格式，不能将该来源作为视频创建任务')
    if not metadata.title:
        return failure('remote', source, 'INCOMPLETE_METADATA', '来源未返回可确认的视频标题')
    best = max(videos, key=lambda f: number(f.get('height')) or 0)
    thumb = metadata.thumbnail_url
    if thumb and urlsplit(thumb).scheme not in ('http', 'https'):
        thumb = None
    return {'ok': True, 'kind': 'remote', 'source': metadata.webpage_url or source,
            'title': metadata.title, 'title_source': 'metadata', 'thumbnail': thumb,
            'duration': number(raw.get('duration')),
            'video': {'width': number(raw.get('width')) or number(best.get('width')),
                      'height': number(raw.get('height')) or number(best.get('height'))}}
