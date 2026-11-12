"""失败日志与暖机的回归测试。

两条约束:
  · 引擎推理失败时,日志里必须留下原因(而不是只有 ``result=<none>``),且级别是 error;
  · 暖机只碰已构建的环境:未注册/未构建的 profile 直接跳过,不触发构建、不抛异常。
"""
import logging
import os
import unittest
from unittest.mock import patch

from domains.engines.base.model import BaseModel, _summarize_error
from domains.engines.environments import warm


class _Captured(logging.Handler):
    def __init__(self):
        super().__init__()
        self.records = []

    def emit(self, record):
        self.records.append(record)


class _Failing(BaseModel):
    _RECLAIM_AFTER_INFER = False

    def _load_impl(self, *args, **kwargs):
        pass

    def _infer_impl(self, input_data=None, **kwargs):
        raise TypeError("_infer_impl() missing 1 required positional argument: 'input_data'")


class _Working(BaseModel):
    _RECLAIM_AFTER_INFER = False

    def _load_impl(self, *args, **kwargs):
        pass

    def _infer_impl(self, input_data=None, **kwargs):
        return {"duration": 1.5}


def _ready(model):
    model._is_loaded = True
    model._sp_proc = None
    model._env_session = None
    model.device = "cpu"
    return model


class SummarizeErrorTests(unittest.TestCase):
    def test_type_and_first_line_only(self):
        class MultiLine(Exception):
            def __str__(self):
                return "first line\nsecond line\nthird"

        self.assertEqual(_summarize_error(MultiLine()), "MultiLine: first line")

    def test_no_message_uses_type_name(self):
        self.assertEqual(_summarize_error(RuntimeError()), "RuntimeError")

    def test_long_message_is_truncated(self):
        text = _summarize_error(ValueError("x" * 1000))
        self.assertLessEqual(len(text), 400)
        self.assertTrue(text.endswith("..."))

    def test_broken_str_does_not_raise(self):
        class Broken(Exception):
            def __str__(self):
                raise RuntimeError("boom")

        self.assertEqual(_summarize_error(Broken()), "Broken")


class InferFailureLogTests(unittest.TestCase):
    def test_failure_line_carries_reason_at_error_level(self):
        handler = _Captured()
        logger = logging.getLogger("domains.engines.base.model")
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            with self.assertRaises(TypeError):
                _ready(_Failing()).infer()
        finally:
            logger.removeHandler(handler)

        failures = [r for r in handler.records if "执行失败" in r.getMessage()]
        self.assertEqual(len(failures), 1, [r.getMessage() for r in handler.records])
        self.assertEqual(failures[0].levelno, logging.ERROR)
        self.assertIn("_infer_impl", failures[0].getMessage())
        self.assertIn("TypeError", failures[0].getMessage())

    def test_success_still_logs_info_with_result(self):
        handler = _Captured()
        logger = logging.getLogger("domains.engines.base.model")
        logger.addHandler(handler)
        logger.setLevel(logging.DEBUG)
        try:
            _ready(_Working()).infer(input_data="x")
        finally:
            logger.removeHandler(handler)

        done = [r for r in handler.records if "执行完成" in r.getMessage()]
        self.assertEqual(len(done), 1, [r.getMessage() for r in handler.records])
        self.assertEqual(done[0].levelno, logging.INFO)
        self.assertIn("duration=1.5", done[0].getMessage())


class WarmTests(unittest.TestCase):
    def test_disabled_switch(self):
        with patch.dict(os.environ, {"ATELIER_ENGINE_WARM": "off"}):
            self.assertTrue(warm.disabled())
        with patch.dict(os.environ, {"ATELIER_ENGINE_WARM": ""}):
            self.assertFalse(warm.disabled())

    def test_unknown_profile_is_skipped_without_touching_envs(self):
        result = warm.warm_profile("no-such-profile")
        self.assertEqual(result["status"], "unavailable")

    def test_describe_lists_modules(self):
        text = warm.describe({"status": "ready", "modules": {"torch": 1.5, "pyannote.audio": 9.9}})
        self.assertEqual(text, "torch 1.5, pyannote.audio 9.9")


if __name__ == "__main__":
    unittest.main()
