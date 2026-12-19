"""General image conversion and export, backed by the existing implementations."""
from pathlib import Path
from domains.engines.media.ffmpeg_tools import FfmpegTools
from domains.engines.media.ffmpeg_tool import resolve_output_format


def image_tool(operation,source,output,seek=0,width=None,height=None,output_format=None):
    source,output=Path(source),Path(output)
    if operation=='convert':FfmpegTools.convert_image(source,output,output_format=output_format)
    elif operation=='screenshot':FfmpegTools.screenshot(source,output,seek=seek,output_format=output_format)
    elif operation=='crop':FfmpegTools.crop_image_to_size(source,output,width,height,output_format=output_format)
    elif operation=='export':
        from PIL import Image
        from domains.engines.media.qwen_image21._common import flatten_rgba
        with Image.open(source) as image:
            if image.size!=(width,height):image=image.resize((width,height),Image.Resampling.LANCZOS)
            pil_format = {'MJPEG': 'JPEG', 'JPG': 'JPEG', 'JPEG': 'JPEG',
                          'PNG': 'PNG', 'WEBP': 'WEBP'}.get(resolve_output_format(output, output_format, 'jpeg').upper(), 'JPEG')
            flatten_rgba(image).save(output, pil_format, quality=95)
    else:raise ValueError(f'未知图像操作: {operation}')
    return {'path':str(output)}
