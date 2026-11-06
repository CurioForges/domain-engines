"""引擎域日志桥的约束：任何来源的记录都必须被规范成合法的内核字段。"""
import json
import logging
import math
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from domains.engines.base import kernel_logging
from domains.engines.base.ipc import install_sink


class _FakeLogger:
    def __init__(self):
        self.calls = []

    def _record(self, method, message, fields):
        self.calls.append((method, message, fields))

    def debug(self, message, **fields): self._record("debug", message, fields)
    def info(self, message, **fields): self._record("info", message, fields)
    def warn(self, message, **fields): self._record("warn", message, fields)
    def error(self, message, **fields): self._record("error", message, fields)


class NormalizeTests(unittest.TestCase):
    def test_standard_levels_map_to_logger_methods(self):
        for level, method in [("DEBUG", "debug"), ("INFO", "info"), ("WARNING", "warn"),
                              ("warn", "warn"), ("ERROR", "error"), ("CRITICAL", "error")]:
            self.assertEqual(kernel_logging.normalize({"level": level, "message": "x"})[0], method)

    def test_custom_level_names_fall_back_to_levelno(self):
        self.assertEqual(kernel_logging.normalize({"level": "Level 15", "levelno": 15, "message": "x"})[0], "debug")
        self.assertEqual(kernel_logging.normalize({"level": "Level 25", "levelno": 25, "message": "x"})[0], "info")
        self.assertEqual(kernel_logging.normalize({"level": "Level 35", "levelno": 35, "message": "x"})[0], "warn")
        self.assertEqual(kernel_logging.normalize({"level": "Level 45", "levelno": 45, "message": "x"})[0], "error")
        self.assertEqual(kernel_logging.normalize({"level": "BOGUS", "message": "x"})[0], "info")

    def test_message_is_always_a_string(self):
        method, message, fields = kernel_logging.normalize({"message": None})
        self.assertEqual(method, "info")
        self.assertTrue(message)
        self.assertEqual(fields, {})

    def test_message_is_truncated(self):
        _, message, _ = kernel_logging.normalize({"message": "x" * 50000})
        self.assertEqual(len(message), 16000)

    def test_non_serializable_message_falls_back(self):
        class Bad:
            def __str__(self):
                raise RuntimeError("no")
        _, message, _ = kernel_logging.normalize({"message": Bad()})
        self.assertTrue(message, "无法字符串化的消息也要给一段合法文本")

    def test_text_fields_are_trimmed_and_truncated(self):
        _, _, fields = kernel_logging.normalize({"message": "x", "layer": "  ENGINES  ",
                                                 "component": "C" * 100, "phase": "p" * 300})
        self.assertEqual(fields["layer"], "ENGINES")
        self.assertEqual(len(fields["component"]), 64)
        self.assertEqual(len(fields["phase"]), 128)

    def test_timestamp_must_be_finite_positive(self):
        for ts in (0, -1, math.inf, math.nan, "123", None):
            _, _, fields = kernel_logging.normalize({"message": "x", "ts": ts})
            self.assertNotIn("ts", fields)
        _, _, fields = kernel_logging.normalize({"message": "x", "ts": 1700000000.5})
        self.assertEqual(fields["ts"], 1700000000.5)

    def test_progress_fields_are_validated(self):
        _, _, fields = kernel_logging.normalize({"message": "p", "ephemeral": True, "key": "k",
                                                 "frac": 3.5, "done": True, "waiting": 1})
        self.assertTrue(fields["ephemeral"])
        self.assertEqual(fields["key"], "k")
        self.assertEqual(fields["frac"], 1.0)          # 夹到 0..1
        self.assertTrue(fields["done"])
        self.assertNotIn("waiting", fields)            # 非 True 不算

        _, _, fields = kernel_logging.normalize({"message": "p", "ephemeral": True, "frac": math.nan})
        self.assertNotIn("frac", fields)

    def test_unknown_keys_are_dropped(self):
        _, _, fields = kernel_logging.normalize({"message": "x", "evil": object(), "ts": 1.0})
        self.assertNotIn("evil", fields)

    def test_non_dict_payload_is_tolerated(self):
        method, message, fields = kernel_logging.normalize("plain text")
        self.assertEqual(method, "info")
        self.assertEqual(message, "plain text")


class EmitTests(unittest.TestCase):
    def test_emit_calls_the_matching_logger_method(self):
        sdk = SimpleNamespace(logger=_FakeLogger())
        kernel_logging.emit(sdk, {"level": "WARNING", "message": "boom", "layer": "ENGINES"})
        self.assertEqual(sdk.logger.calls[0][0], "warn")
        self.assertEqual(sdk.logger.calls[0][2]["layer"], "ENGINES")

    def test_emit_never_raises(self):
        class Broken:
            def info(self, *args, **kwargs):
                raise RuntimeError("kernel gone")
            warn = error = debug = info
        kernel_logging.emit(SimpleNamespace(logger=Broken()), {"message": "x"})   # 不抛

    def test_empty_message_gets_placeholder(self):
        sdk = SimpleNamespace(logger=_FakeLogger())
        kernel_logging.emit(sdk, {"message": ""})
        self.assertEqual(sdk.logger.calls[0][1], "(空日志)")


class ChildPayloadTests(unittest.TestCase):
    def test_record_payload_is_json_serializable(self):
        record = logging.LogRecord("engine", logging.WARNING, __file__, 1, "msg %s", ("arg",), None)
        record.layer = "ENGINES"
        record.component = "Whisper"
        record.phase = "infer:abc"
        payload = kernel_logging.record_to_payload(record, identity="fallback")
        self.assertEqual(payload["level"], "WARNING")
        self.assertEqual(payload["message"], "msg arg")
        self.assertEqual(payload["component"], "Whisper")
        json.dumps(payload)   # 必须可序列化

    def test_record_payload_uses_identity_when_component_missing(self):
        record = logging.LogRecord("engine", logging.INFO, __file__, 1, "m", (), None)
        payload = kernel_logging.record_to_payload(record, identity="Worker")
        self.assertEqual(payload["component"], "Worker")

    def test_child_sink_forwards_valid_payloads(self):
        captured = []
        install_sink(captured.append, identity="Worker")
        try:
            logging.getLogger("engine.test").warning("hello %s", "world")
        finally:
            root = logging.getLogger()
            for handler in list(root.handlers):
                root.removeHandler(handler)
        self.assertTrue(captured)
        payload = captured[-1]
        self.assertEqual(payload["level"], "WARNING")
        self.assertEqual(payload["message"], "hello world")
        self.assertEqual(payload["component"], "Worker")
        json.dumps(payload)

    def test_child_sink_skips_console_only(self):
        captured = []
        install_sink(captured.append, identity="Worker")
        try:
            record = logging.LogRecord("engine", logging.INFO, __file__, 1, "heartbeat", (), None)
            record.console_only = True
            logging.getLogger("engine.test").handle(record)
        finally:
            root = logging.getLogger()
            for handler in list(root.handlers):
                root.removeHandler(handler)
        self.assertEqual(captured, [])


if __name__ == "__main__":
    unittest.main()
