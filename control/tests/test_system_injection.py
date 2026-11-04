from types import SimpleNamespace
import unittest

from domains.engines.control.domain import SYSTEM_MAX_CHARS, _Session, _validate_system


class SystemInjectionContractTest(unittest.TestCase):
    def test_system_text_validation(self):
        self.assertIsNone(_validate_system(None))
        self.assertEqual(_validate_system('任务'), '任务')
        with self.assertRaises(TypeError):
            _validate_system(123)
        with self.assertRaises(ValueError):
            _validate_system('x' * (SYSTEM_MAX_CHARS + 1))
        self.assertEqual(len(_validate_system('x' * SYSTEM_MAX_CHARS)), SYSTEM_MAX_CHARS)

    def test_session_keeps_the_injected_system_text(self):
        declaration = SimpleNamespace(handler='UIVenusEngine')
        session = _Session(('UIVenusEngine', 'publishers'), declaration, SimpleNamespace(), 'publishers', {}, system='稳定任务')
        self.assertEqual(session.system, '稳定任务')
        self.assertEqual(session.session_id, 'UIVenusEngine:publishers')
