"""call_context：嵌套引擎必须沿用父调用的 id，不能被 None 覆盖掉。"""
import os
import sys
import unittest

sys.path.insert(0, '.')

from domains.engines.execution import call_context as cc


class CallContextTests(unittest.TestCase):
    def tearDown(self):
        os.environ.pop(cc._ENV, None)
        cc.set_current(None)

    def test_none_keeps_inherited_id(self):
        os.environ[cc._ENV] = 'outer-call'
        cc.set_current(None)                      # 嵌套 worker 的请求没有自己的 call_id
        self.assertEqual(cc.current(), 'outer-call')

    def test_explicit_id_overrides_inherited(self):
        os.environ[cc._ENV] = 'outer-call'
        cc.set_current('inner-call')
        self.assertEqual(cc.current(), 'inner-call')
        self.assertEqual(os.environ[cc._ENV], 'inner-call')

    def test_fresh_worker_without_env_has_no_id(self):
        os.environ.pop(cc._ENV, None)
        cc.set_current(None)
        self.assertIsNone(cc.current())


if __name__ == '__main__':
    unittest.main()
