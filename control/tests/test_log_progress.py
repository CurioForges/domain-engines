"""下载进度条折叠：一条 ephemeral 行代替每帧一条，且不误伤普通日志。

背景：modelscope 的 tqdm 每重绘一次就经日志桥进一条记录（实测 17–20 条/秒，
一次 3G 权重几万条），把运行日志和历史一起冲掉。``collapse_progress`` 在域边界
把它们压成 ``key='download:<文件>'`` 的单行。
"""
import sys
import unittest

sys.path.insert(0, '.')

from domains.engines.base import kernel_logging as kl


def _bar(name, pct, done, total, rate='11.1MB/s'):
    return (f"Downloading [{name}]: {pct:3d}%|{'#' * 5:<20}| {done}/{total} "
            f"[02:25<00:33, {rate}]\x1b[A\x1b[A")


class ProgressCollapseTests(unittest.TestCase):
    def setUp(self):
        kl._PROGRESS_SEEN.clear()

    def test_bar_becomes_one_ephemeral_line(self):
        out = kl.collapse_progress({'level': 'WARNING', 'message': _bar('gpt.pth', 39, '227M', '579M')})
        self.assertEqual(out['key'], 'download:gpt.pth')
        self.assertTrue(out['ephemeral'])
        self.assertAlmostEqual(out['frac'], 0.39)
        self.assertFalse(out['waiting'], 'waiting 是"排队等资源"，下载在跑不能置真')
        self.assertFalse(out['done'])
        self.assertIn('gpt.pth', out['message'])
        self.assertNotIn('\x1b', out['message'], 'ANSI 控制码必须剥掉')

    def test_repeat_frames_are_throttled(self):
        first = kl.collapse_progress({'level': 'WARNING', 'message': _bar('gpt.pth', 39, '227M', '579M')})
        again = kl.collapse_progress({'level': 'WARNING', 'message': _bar('gpt.pth', 39, '229M', '579M')})
        self.assertIsNotNone(first)
        self.assertIsNone(again, '1 秒内且进度没涨 1% 的重绘不该发')

    def test_completion_turns_informational(self):
        out = kl.collapse_progress({'level': 'WARNING', 'message': _bar('codec.pth', 100, '579M', '579M')})
        self.assertEqual(out['level'], 'INFO')
        self.assertTrue(out['done'])
        self.assertFalse(out['waiting'])

    def test_plain_logs_pass_through_untouched(self):
        info = {'level': 'INFO', 'message': 'S01 音源分离完成 vocals=abc'}
        self.assertIs(kl.collapse_progress(info), info)
        retry = {'level': 'WARNING', 'message': 'Downloading: x failed, reason: timeout will retry'}
        self.assertIs(kl.collapse_progress(retry), retry, '不是进度条形状就不能折')
        pct = {'level': 'INFO', 'message': '比例 5%|3'}
        self.assertIs(kl.collapse_progress(pct), pct, '只有 5%| 没有进度条结构也不能折')

    def test_library_agnostic_shapes(self):
        """不是只有 modelscope 一种写法：HF hub 无前缀、tqdm 小写单位都要认。"""
        cases = {
            'model.safetensors: 33%|###3| 380M/1.11G [01:15<01:02, 12.7MB/s]': 'model.safetensors',
            '100%|##########| 4.17k/4.17k [00:00<00:00, 10.6kB/s]': '模型权重',
        }
        for text, expected in cases.items():
            kl._PROGRESS_SEEN.clear()
            out = kl.collapse_progress({'level': 'WARNING', 'message': text})
            self.assertIsNotNone(out, text)
            self.assertEqual(out['key'], f'download:{expected}', text)
            self.assertNotIn('\x1b', out['message'])

    def test_multi_frame_line_uses_latest(self):
        """tqdm 在管道里偶尔不换行，一行会拼两帧：要取最后一个（最新进度）。"""
        line = (_bar('README.md', 100, '4.17k', '4.17k')
                + _bar('README.md', 5, '0.2k', '4.17k'))
        out = kl.collapse_progress({'level': 'WARNING', 'message': line})
        self.assertAlmostEqual(out['frac'], 0.05, msg='应该取行内最后一帧')
        self.assertFalse(out['done'])


if __name__ == '__main__':
    unittest.main()
