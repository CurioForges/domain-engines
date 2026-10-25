"""Tool operations whose implementation must remain in execution environments."""
def media_metadata(path):
    from domains.engines.media.ffmpeg_tool import FfmpegTool
    width, height = FfmpegTool.get_video_dimensions(path)
    return {'width': width, 'height': height}


def split_support(lang):
    from domains.engines.llm.split_predictor import SplitPredictorEngine
    return {'supported': SplitPredictorEngine.supports(lang)}
