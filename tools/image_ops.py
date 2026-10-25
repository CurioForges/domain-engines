"""General image conversion and export, backed by the existing implementations."""
from pathlib import Path
from domains.engines.media.ffmpeg_tools import FfmpegTools


def image_tool(operation,source,output,seek=0,width=None,height=None):
    source,output=Path(source),Path(output)
    if operation=='convert':FfmpegTools.convert_image(source,output)
    elif operation=='screenshot':FfmpegTools.screenshot(source,output,seek=seek)
    elif operation=='crop':FfmpegTools.crop_image_to_size(source,output,width,height)
    elif operation=='export':
        from PIL import Image
        from domains.engines.media.qwen_image21._common import flatten_rgba
        with Image.open(source) as image:
            if image.size!=(width,height):image=image.resize((width,height),Image.Resampling.LANCZOS)
            flatten_rgba(image).save(output,'JPEG',quality=95)
    else:raise ValueError(f'未知图像操作: {operation}')
    return {'path':str(output)}
