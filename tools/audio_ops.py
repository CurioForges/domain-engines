"""Engine-owned audio tools. No task or pipeline implementation imports."""
from pathlib import Path


def extract_audio(input_path,output_path,output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    output=Path(output_path)
    FfmpegTools.extract_audio(Path(input_path),output,output_format=output_format)
    return {'path':str(output)}


def detect_pauses(path):
    from domains.engines.media.pause_detect import detect_pauses_file
    pauses=detect_pauses_file(Path(path))
    return {'syllable':pauses.syllable,'phrase':pauses.phrase,'cores':pauses.cores}


def voice_ref_metrics(audio, sampling_rate):
    from domains.engines.media.audio_quality import voice_ref_components
    from domains.engines.media.speech_rate import analyze
    return {'components':voice_ref_components(audio,sampling_rate),
            'n_syllables':analyze(audio,sampling_rate).n_syllables}


def extract_audio_segment(source, output, span, denoise=False, output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    FfmpegTools.extract_audio_segment(source=Path(source),output=Path(output),span=tuple(span),denoise=denoise,output_format=output_format)
    return {'path':str(output)}


def score_audio_span(audio_path,start_sec,dur_sec):
    from domains.engines.media.audio_quality import score_span
    return score_span(audio_path,start_sec,dur_sec)


def concat_audio(chunks,output_path,output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    FfmpegTools.concat_audio_segments([Path(p) for p in chunks],Path(output_path),output_format=output_format)
    return {'path':str(output_path)}


def fit_audio_duration(source,output,target_dur,output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    FfmpegTools.fit_audio_duration(Path(source),Path(output),target_dur,output_format=output_format)
    return {'path':str(output)}


def mix_stems(stems,output,output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    FfmpegTools.mix_stems([Path(p) for p in stems],Path(output),output_format=output_format)
    return {'path':str(output)}


def measure_loudness(path):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    return FfmpegTools.measure_loudness_lufs(Path(path))


def normalize_video(input_path, output_path, output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    return {'path': str(FfmpegTools.normalize_source_to_sdr8(Path(input_path), Path(output_path), output_format=output_format))}


def ingest_video(url, output_dir=None, config=None, outputs=None, output_formats=None):
    import shutil
    import tempfile
    from dataclasses import asdict
    from domains.engines.media.youtube_ingest import YouTubeIngest, IngestConfig
    temp_work = output_dir is None
    if temp_work:
        import os
        root = Path(os.environ.get('ATELIER_ROOT') or Path.cwd()).resolve()
        work = root / 'data' / '.work'
        work.mkdir(parents=True, exist_ok=True)
        output_dir = tempfile.mkdtemp(prefix='ingest-', dir=str(work))
    meta, video, cover = YouTubeIngest(IngestConfig(**(config or {}))).ingest(url, Path(output_dir))
    video_path = Path(video)
    cover_path = Path(cover) if cover else None
    if outputs:
        if 'video' in outputs:
            dst = Path(outputs['video'])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(video_path), str(dst))
            video_path = dst
        if cover_path is not None and 'cover' in outputs:
            dst = Path(outputs['cover'])
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(cover_path), str(dst))
            cover_path = dst
    if temp_work:
        shutil.rmtree(output_dir, ignore_errors=True)
    return {'metadata': asdict(meta), 'video': str(video_path),
            'cover': str(cover_path) if cover_path else None}


def probe_media(path):
    from domains.engines.media.ffmpeg_tool import FfmpegTool
    return {'duration': FfmpegTool.get_duration(Path(path)),
            'video_stream': FfmpegTool.probe_video_stream(Path(path))}


def mux_media(video_path, audio_path, output_path, progress_key='', progress_total=0, output_format=None):
    from domains.engines.media.ffmpeg_tools import FfmpegTools
    result = FfmpegTools.mux_video_audio(Path(video_path), Path(audio_path), Path(output_path),
                                        progress_key=progress_key, progress_total=progress_total,
                                        output_format=output_format)
    if isinstance(result, dict):
        result['path'] = str(output_path)
    return result
