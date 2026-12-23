"""MiniMax H3 视频引擎的单元测试(不需要 GPU 与真权重;需要 h3 专属环境里的 diffusers 0.40,主环境自动跳过)。

运行:在 h3 专属环境里 run ``python -m unittest domains.engines.tests.test_minimax_h3 -v``
覆盖:AdaLN 外置与官方前向逐位一致(小配置随机初始化)· 缺时间步显式报错 · 官方帧数取整 · 三种关键帧对齐指令句式 · 权重清单大小。
真权重的结果对拍(与"两卡按层切分"老路径 / ComfyUI 实现)见设计文档 §5、§10,属手工回归工具。
"""
from __future__ import annotations

import copy
import unittest

from domains.engines.media.minimax_h3 import _common as C

try:
    import torch
    from diffusers import MiniMaxH3Transformer3DModel
    _HAS_H3 = True
except ImportError:                                    # 主环境没有 H3(diffusers 0.39)
    _HAS_H3 = False

_TINY = dict(num_attention_heads=2, attention_head_dim=128, hidden_size=64, num_layers=3, num_refiner_layers=1,
             ffn_dim=128, in_channels=4, audio_in_channels=8, patch_size=[1, 2, 2], text_dim=48, freq_dim=32,
             time_embed_hidden_dim=64, time_embed_dim=40, rope_freq_dim=16)


def _inputs(timestep):
    g = torch.Generator().manual_seed(1)
    n_txt, n_vid, n_aud = 7, 12, 5
    seq = n_txt + n_vid + n_aud
    perm = torch.randperm(seq, generator=g)
    text_idx, vid_idx, aud_idx = (perm[:n_txt].sort().values, perm[n_txt:n_txt + n_vid].sort().values,
                                  perm[n_txt + n_vid:].sort().values)
    tags = torch.empty(seq, dtype=torch.long)
    tags[vid_idx], tags[text_idx], tags[aud_idx] = 0, 1, 2
    return dict(hidden_states=torch.randn(1, n_vid, 16, generator=g), audio_hidden_states=torch.randn(1, n_aud, 8, generator=g),
                encoder_hidden_states=torch.randn(1, n_txt, 48, generator=g), timestep=timestep,
                timestep_indices=torch.randint(0, len(timestep), (seq,), generator=g), token_tags=tags,
                position_ids=torch.randint(0, 8, (seq, 3), generator=g), video_indices=vid_idx, audio_indices=aud_idx,
                text_indices=text_idx, return_dict=False)


@unittest.skipUnless(_HAS_H3, "需要 h3 专属环境(diffusers 0.40 的 MiniMaxH3)")
class AdaLNSplitTest(unittest.TestCase):
    def setUp(self):
        from domains.engines.media.minimax_h3.adaln import compute_table, install
        torch.manual_seed(0)
        ref = MiniMaxH3Transformer3DModel(**_TINY)
        for name, mod in ref.named_modules():          # 与真实检查点同口径的混合精度
            if name and not any(k in name for k in MiniMaxH3Transformer3DModel._keep_in_fp32_modules):
                for p in mod.parameters(recurse=False):
                    p.data = p.data.to(torch.bfloat16)
        self.ref = ref.eval()
        self.steps = [torch.tensor([0.93, 0.71, 0.0]), torch.tensor([0.5, 0.2, 0.0]), torch.tensor([0.05, 0.0])]
        self.split = copy.deepcopy(self.ref)
        install(self.split, compute_table(self.ref, [t for ts in self.steps for t in ts]))

    def test_bitwise_equal_to_official(self):
        with torch.inference_mode():
            for ts in self.steps:
                a, b = self.ref(**_inputs(ts)), self.split(**_inputs(ts))
                for x, y in zip(a, b):
                    self.assertTrue(torch.equal(x, y), f"时间步 {ts.tolist()} 输出与官方前向不逐位一致")

    def test_missing_timestep_raises(self):
        with torch.inference_mode(), self.assertRaises(KeyError):
            self.split(**_inputs(torch.tensor([0.123])))


class CommonTest(unittest.TestCase):
    def test_snap_frames_official(self):
        for n, want in ((120, 124), (124, 124), (125, 141), (192, 192), (243, 243), (345, 345)):
            self.assertEqual(C.snap_frames(n), want)

    def test_align_instruction_first_line_forms(self):
        self.assertEqual(C.align_instruction(("first",), 8.0),
                         "For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) "
                         "is fully referenced.")
        self.assertIn("aligns with the 8.00-second mark", C.align_instruction(("first", "last"), 8.0))
        self.assertIn("<Picture 1> (from [Shot 1]) aligns with the 5.17-second mark",
                      C.align_instruction(("last",), 124 / 24))
        with self.assertRaises(ValueError):
            C.align_instruction(("middle",), 1.0)

    def test_manifest_sizes_match_disk(self):
        present = 0
        for rel, size, sha in list(C.COMFY_FILES.values()):
            p = C.root() / "comfy" / rel
            self.assertEqual(len(sha), 64)
            if p.is_file():
                present += 1
                self.assertEqual(p.stat().st_size, size, str(p))
        for rel, size, sha in C.BASE_FILES:
            p = C.base_dir() / rel
            self.assertEqual(len(sha), 64)
            if p.is_file():
                present += 1
                self.assertEqual(p.stat().st_size, size, str(p))
        if present == 0:
            self.skipTest("本机没有 H3 权重")


@unittest.skipUnless(_HAS_H3, "需要 h3 专属环境(diffusers 0.40 的 MiniMaxH3)")
class RefineWindowTest(unittest.TestCase):
    def test_single_window_when_it_fits(self):
        from domains.engines.media.minimax_h3.refine import Window, plan_windows
        self.assertEqual(plan_windows(57, 1008, 773, 58_300, 5), [Window(0, 57, 0)])

    def test_windows_aligned_pinned_and_within_cap(self):
        from domains.engines.media.minimax_h3.refine import CLIP_LATENTS, plan_windows
        for n, cap in ((57, 55_000), (57, 30_000), (92, 58_000), (22, 12_000)):
            wins = plan_windows(n, 1008, 773, cap, 5)
            self.assertGreater(len(wins), 1)
            self.assertEqual((wins[0].start, wins[0].pinned, wins[-1].end), (0, 0, n))
            for a, b in zip(wins, wins[1:]):
                self.assertEqual(a.end, b.start)
                self.assertEqual(b.start % CLIP_LATENTS, 0)
                self.assertEqual(b.pinned, 5)
            for w in wins:
                self.assertLessEqual(773 + (w.end - w.start + w.pinned) * 1008, cap)

    def test_rows_roundtrip_matches_official_unpack(self):
        from domains.engines.media.minimax_h3.refine import unpatchify, video_rows
        x = torch.randn(1, 24, 7, 6, 10)
        rows = video_rows(x, (1, 2, 2))
        self.assertEqual(tuple(rows.shape), (7, 15, 96))
        self.assertTrue(torch.equal(unpatchify(rows.reshape(-1, 96), 7, 6, 10, 24, (1, 2, 2)), x))

@unittest.skipUnless(_HAS_H3, "需要 h3 专属环境(diffusers 0.40 的 MiniMaxH3)")
class RefineGridTest(unittest.TestCase):
    """三模式统一链路:修整起点 σ 0.8 落在各变体加速 LoRA 的网格上(FL2VA 8 步末尾 2 步、Ref2VA 4 步末尾 1 步)。"""

    def setUp(self):
        if not (C.base_dir() / "scheduler" / "scheduler_config.json").is_file():
            self.skipTest("本机没有 H3 调度器配置")

    def test_default_start_on_both_grids(self):
        self.assertEqual([round(float(x), 4) for x in C.refine_grid("fl2va")], [0.8, 0.6316, 0.0])
        self.assertEqual([round(float(x), 4) for x in C.refine_grid("ref2va")], [0.8, 0.0])

    def test_off_grid_start_raises(self):
        with self.assertRaises(ValueError):
            C.refine_grid("fl2va", 0.85)


if __name__ == "__main__":
    unittest.main()
