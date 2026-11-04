"""来源域重启后旧会话必须失效：按 (domain_id, instance_id) 判活。"""
import asyncio
import unittest
from types import SimpleNamespace

from domains.engines.control.domain import EngineDomain


def make_domain():
    domain = EngineDomain.__new__(EngineDomain)  # 只测会话回收逻辑，跳过模型发现与 SDK 装配
    domain.sessions = {}
    domain.sdk = SimpleNamespace(logger=SimpleNamespace(
        info=lambda *args, **kwargs: None, warning=lambda *args, **kwargs: None))
    unloaded = []

    async def fake_unload(key, call_id=None):
        unloaded.append(key)
        domain.sessions.pop(key, None)

    domain._session_unload = fake_unload
    return domain, unloaded


def snapshot(*domains):
    return {'domains': [{'domain_id': name, 'status': status, 'instance_id': instance}
                        for name, status, instance in domains]}


class PruneSessionsTest(unittest.TestCase):
    def test_prunes_when_owner_instance_changes(self):
        domain, unloaded = make_domain()
        key = ('publishers', 'UIVenusEngine')
        domain.sessions[key] = SimpleNamespace(owner_instance='10')
        asyncio.run(domain._prune_sessions(snapshot(('publishers', 'active', 11), ('web', 'active', 5))))
        self.assertEqual(unloaded, [key])

    def test_keeps_session_when_instance_matches(self):
        domain, unloaded = make_domain()
        key = ('publishers', 'UIVenusEngine')
        domain.sessions[key] = SimpleNamespace(owner_instance='11')
        asyncio.run(domain._prune_sessions(snapshot(('publishers', 'draining', 11))))
        self.assertEqual(unloaded, [])

    def test_prunes_when_owner_disappears(self):
        domain, unloaded = make_domain()
        key = ('publishers', 'UIVenusEngine')
        domain.sessions[key] = SimpleNamespace(owner_instance='11')
        asyncio.run(domain._prune_sessions(snapshot(('web', 'active', 5))))
        self.assertEqual(unloaded, [key])

    def test_unknown_owner_instance_only_falls_back_to_domain_liveness(self):
        domain, unloaded = make_domain()
        key = ('publishers', 'UIVenusEngine')
        domain.sessions[key] = SimpleNamespace(owner_instance=None)
        asyncio.run(domain._prune_sessions(snapshot(('publishers', 'active', 12))))
        self.assertEqual(unloaded, [], '取不到旧代际时不应误杀仍在线的会话')


if __name__ == '__main__':
    unittest.main()
