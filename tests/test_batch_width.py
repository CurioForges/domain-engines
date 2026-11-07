import unittest

from domains.engines.base.concurrent import _ConcurrentMixin


class _Replicated(_ConcurrentMixin):
    CPU_ONLY = False
    MULTI_STAGE = False
    MODEL_PARALLEL = False
    VRAM_GB = 0.0


class _ModelParallel(_ConcurrentMixin):
    CPU_ONLY = False
    MULTI_STAGE = False
    MODEL_PARALLEL = True
    VRAM_GB = 0.0


class _CpuOnly(_ConcurrentMixin):
    CPU_ONLY = True
    MULTI_STAGE = False
    MODEL_PARALLEL = False
    VRAM_GB = 0.0


class BatchWidthTest(unittest.TestCase):
    def test_replicated_engine_spreads_across_cards(self):
        self.assertEqual(_Replicated.batch_width(2, 4, 16.0), 2)
        self.assertEqual(_Replicated.batch_width(2, 1, 16.0), 1)

    def test_model_parallel_engine_is_never_replicated(self):
        """本地 Ollama 引擎声明 MODEL_PARALLEL：跨卡分片由引擎自己负责，批量只能单实例顺序跑。"""
        self.assertEqual(_ModelParallel.batch_width(2, 4, 16.0), 1)
        self.assertEqual(_ModelParallel.batch_width(8, 64, 24.0), 1)

    def test_cpu_only_engine_stays_single(self):
        self.assertEqual(_CpuOnly.batch_width(2, 4, 16.0), 1)


if __name__ == "__main__":
    unittest.main()
