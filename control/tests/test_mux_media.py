"""Real FFmpeg termination and track-length regression (no GPU)."""
import json
import math
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from domains.engines.media.ffmpeg_tool import FfmpegTool
from domains.engines.media.ffmpeg_tools import FfmpegTools


class MuxMediaTests(unittest.TestCase):
    def test_invalid_video_duration_never_starts_mux(self):
        for duration in (0, -1, math.inf, math.nan):
            with self.subTest(duration=duration), \
                 patch.object(FfmpegTool, 'get_duration', return_value=duration), \
                 patch.object(FfmpegTool, 'run') as run:
                with self.assertRaises(ValueError):
                    FfmpegTools.mux_video_audio('video', 'audio', 'output')
                run.assert_not_called()

    def test_real_mux_preserves_video_with_short_and_long_audio(self):
        with tempfile.TemporaryDirectory(dir='tmp', prefix='mux-regression-') as tmp:
            root=Path(tmp)
            video=root/'video.mp4'
            subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',
                            'color=c=black:s=64x64:r=25:d=1.2','-c:v','libx264',str(video)],
                           check=True,timeout=15)
            for length in (0.4, 2.0):
                with self.subTest(audio_duration=length):
                    audio=root/f'audio-{length}.wav'
                    output=root/f'output-{length}.mp4'
                    subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i',
                                    f'sine=frequency=440:duration={length}',str(audio)],
                                   check=True,timeout=15)
                    # Bound the real FfmpegTool invocation in a separate process so
                    # the old infinite-apad implementation cannot hang the test.
                    code=('from domains.engines.media.ffmpeg_tools import FfmpegTools;'
                          'FfmpegTools.mux_video_audio(*'+repr((str(video),str(audio),str(output)))+
                          ',progress_total=999)')
                    import sys
                    subprocess.run([sys.executable,'-c',code],check=True,timeout=15,
                                   capture_output=True,text=True)
                    probe=subprocess.run(['ffprobe','-v','error','-show_streams','-show_format',
                                          '-of','json',str(output)],check=True,timeout=10,
                                         capture_output=True,text=True)
                    data=json.loads(probe.stdout)
                    streams={stream['codec_type']:stream for stream in data['streams']}
                    self.assertEqual(int(streams['video']['nb_frames']),30)
                    self.assertAlmostEqual(float(data['format']['duration']),1.2,delta=0.05)
                    self.assertAlmostEqual(float(streams['audio']['duration']),1.2,delta=0.05)


if __name__=='__main__':
    unittest.main()
