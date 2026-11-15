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


if __name__ == '__main__':
    unittest.main()
