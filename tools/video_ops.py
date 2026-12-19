"""General video tools; timeline planning belongs to callers."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from pathlib import Path

from domains.engines.media.ffmpeg_tools import FfmpegTools
from domains.engines.media.ffmpeg_tool import FfmpegTool


def retime_video_batch(segments):
    import torch
    count=torch.cuda.device_count() if torch.cuda.is_available() else 0
    gpus=list(range(count)) or [None]
    def run(item):
        params=dict(item)
        index=params.pop('index',0)
        params['span']=tuple(params['span'])
        params['gpu']=gpus[index % len(gpus)]
        FfmpegTools.extract_video_speed_segment(**params)
        return {'path':str(params['output'])}
    with ThreadPoolExecutor(max_workers=len(gpus)*3) as pool:
        futures=[pool.submit(copy_context().run,run,item) for item in segments]
        return [future.result() for future in futures]


def extract_video_slice(source,output,span,reencode=False,output_format=None):
    FfmpegTools.extract_video_slice(source,output,tuple(span),reencode=reencode,output_format=output_format)
    return {'path':str(output)}


def concat_videos(clips, output_path, progress_key='', progress_total=0, output_format=None):
    # Only SDK-resolved paths enter the concat demuxer manifest.
    manifest = Path(output_path).with_suffix('.ffconcat')
    entries = [Path(clip).as_posix().replace("'", "'\\''") for clip in clips]
    manifest.write_text("".join(f"file '{entry}'\n" for entry in entries), encoding='utf-8')
    FfmpegTools.concat_videos(manifest, output_path, progress_key=progress_key,
                             progress_total=progress_total, output_format=output_format)
    return {'path': str(output_path)}


def compress_videos(items):
    def run(item,gpu_id=None):
        try:
            FfmpegTool.compress(item['source'],item['output'],gpu_id=gpu_id,
                                output_format=item.get('output_format'),
                                progress_key=item.get('progress_key',''))
            return {'ok':True,'path':str(item['output'])}
        except Exception as exc:
            return {'ok':False,'path':str(item['output']),'error':str(exc)}
    count=FfmpegTool._get_nvenc_gpu_count()
    if len(items)>1 and count>=2:
        with ThreadPoolExecutor(max_workers=count) as pool:
            futures=[pool.submit(copy_context().run,run,item,i % count) for i,item in enumerate(items)]
            return [future.result() for future in futures]
    return [run(item) for item in items]
