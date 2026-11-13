"""环境供给链路：管线声明决定"该建哪些"，预热阶段按 P0 只观察不改行为。"""
import sys
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, '.')

from domains.engines.control import environment_plan as ep
from domains.engines.control.domain import EngineDomain
from domains.engines.environments.profiles import EnvironmentUnavailable

ENGINES = {
    'DemucsEngine': SimpleNamespace(handler='DemucsEngine', env='hf4-media', description=''),
    'WhisperEngine': SimpleNamespace(handler='WhisperEngine', env='hf4-media', description=''),
    'LangIdEngine': SimpleNamespace(handler='LangIdEngine', env='speech', description=''),
    'IndexTTSEngine': SimpleNamespace(handler='IndexTTSEngine', env='indextts', description=''),
    'FaraEngine': SimpleNamespace(handler='FaraEngine', env='fara', description=''),
}


def snapshot(required=('DemucsEngine', 'LangIdEngine'), revision=1):
    return {'owner_epoch': '8', 'revision': revision,
            'pipelines': [{'id': 'video_translate', 'label': '视频翻译'}],
            'engine_requirements': {'engines': list(required),
                                    'pipelines': {'video_translate': list(required)}}}


def make_domain():
    domain = EngineDomain.__new__(EngineDomain)
    domain.engines = dict(ENGINES)
    domain.handler_environments = ep.handler_environments(domain.engines)
    domain.environment_requirements = None
    domain.environment_plan = None
    domain.pipeline_revision = 0
    domain.prewarm_lock = threading.Lock()
    domain.prewarm_state = {}
    domain.prewarm_queue = []
    domain.prewarm_thread = None
    domain.prewarm_requested = False
    domain.prewarm_profiles = {}
    domain.env_progress_log = ''
    domain.env_progress_payload = None
    domain.env_rate = 0
    domain.prewarm_active = True   # 置 true 让 _queue_prewarm 不再起速率采样线程
    domain.loop = None
    domain.logs = []

    def record(level):
        def log(text, **fields):
            domain.logs.append((level, text, fields))
        return log

    domain.sdk = SimpleNamespace(logger=SimpleNamespace(
        info=record('info'), warn=record('warn'), debug=record('debug'), error=record('error')))

    # 预热线程只负责构建，本测试只关心"排了哪些"，因此替换成空实现。
    domain._prewarm_worker = lambda: None
    return domain


class PlanSnapshotTests(unittest.TestCase):
    def setUp(self):
        self.domain = make_domain()

    def test_requirements_arrive_from_pipeline_domain(self):
        result = self.domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        self.assertTrue(result['accepted'])
        self.assertEqual(self.domain.pipeline_revision, 1)
        self.assertEqual(list(result['environment_plan']['needed']), ['hf4-media', 'speech'])
        self.assertEqual(self.domain.environment_plan.skipped[0], 'indextts')

    def test_malformed_snapshot_is_rejected(self):
        for data in (None, [], {'pipelines': 'x'},
                     {'revision': 0, 'pipelines': []},
                     {'revision': 1, 'pipelines': [{'label': '无 id'}]}):
            with self.assertRaises(ValueError):
                self.domain.pipeline_registry_update(SimpleNamespace(data=data))

    def test_newer_revision_replaces_requirement(self):
        self.domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        self.domain.pipeline_registry_update(SimpleNamespace(
            data=snapshot(required=('IndexTTSEngine',), revision=2)))
        self.assertEqual(self.domain.pipeline_revision, 2)
        self.assertEqual(self.domain.environment_plan.needed, ('indextts',))

    def test_planning_never_builds(self):
        self.domain.environment_plan_snapshot(log=True, reason='test')
        self.assertEqual(self.domain.prewarm_queue, [])
        self.assertEqual(self.domain.prewarm_state, {})

    def test_plan_without_declaration_builds_nothing_and_says_why(self):
        result = self.domain.environment_plan_snapshot(log=True, reason='boot')
        self.assertEqual(result.needed, ())
        self.assertFalse(result.has_requirements)
        self.assertIn('尚无管线声明需求', self.domain.logs[-1][1])


class PrewarmPlanTests(unittest.TestCase):
    """预热只建"声明要的且还没建的"；静态清单全建是回滚开关。"""

    def test_prewarm_builds_only_declared_environments(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            started = domain.prewarm(SimpleNamespace(data={}))['started']
        self.assertEqual(started, 2)
        self.assertEqual([profile for _, profile, _ in domain.prewarm_queue],
                         ['hf4-media', 'speech'])
        plan_logs = [text for level, text, _ in domain.logs if text.startswith('[PLAN]')]
        self.assertIn("'hf4-media', 'speech'", plan_logs[-1])
        self.assertIn('本次构建 2 个', plan_logs[-1])

    def test_ledger_records_which_pipeline_needed_it(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            domain.prewarm(SimpleNamespace(data={}))
        self.assertEqual([item[2] for item in domain.prewarm_queue],
                         [('video_translate',), ('video_translate',)])

    def test_ready_environment_is_not_queued(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=lambda profile: None if profile == 'speech'
                   else (_ for _ in ()).throw(EnvironmentUnavailable('未构建'))):
            started = domain.prewarm(SimpleNamespace(data={}))['started']
        self.assertEqual(started, 1)
        self.assertEqual([profile for _, profile, _ in domain.prewarm_queue], ['hf4-media'])
        # 就绪的环境根本不进计划，所以状态里也不该出现它。
        self.assertNotIn('speech', domain.prewarm_state)

    def test_no_declaration_builds_nothing(self):
        domain = make_domain()
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            started = domain.prewarm(SimpleNamespace(data={}))['started']
        self.assertEqual(started, 0)
        self.assertEqual(domain.prewarm_queue, [])
        self.assertIn('尚无管线声明需求', domain.logs[-1][1])

    def test_static_switch_restores_full_build(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch.dict('os.environ', {ep.MODE_ENV: ep.MODE_STATIC}), \
                patch('domains.engines.environments.profiles.python_for',
                      side_effect=EnvironmentUnavailable('未构建')):
            started = domain.prewarm(SimpleNamespace(data={}))['started']
        self.assertEqual(started, 4)
        self.assertEqual([profile for _, profile, _ in domain.prewarm_queue],
                         ['hf4-media', 'speech', 'indextts', 'fara'])

    def test_explicit_targets_are_still_honoured(self):
        domain = make_domain()
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            started = domain.prewarm(SimpleNamespace(data={'targets': ['IndexTTSEngine']}))['started']
        self.assertEqual(started, 1)
        self.assertEqual([profile for _, profile, _ in domain.prewarm_queue], ['indextts'])

    def test_declaration_arriving_after_prewarm_request_builds_missing(self):
        domain = make_domain()
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            self.assertEqual(domain.prewarm(SimpleNamespace(data={}))['started'], 0)
            domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        self.assertEqual([profile for _, profile, _ in domain.prewarm_queue],
                         ['hf4-media', 'speech'])

    def test_declaration_alone_never_starts_a_build(self):
        domain = make_domain()
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        self.assertEqual(domain.prewarm_queue, [])
        self.assertEqual(domain.prewarm_state, {})


class ProgressPayloadTests(unittest.TestCase):
    """web /api/environments 与启动器只消费这一份快照。"""

    def test_payload_reports_needed_ready_total_and_stage(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=EnvironmentUnavailable('未构建')):
            domain.prewarm(SimpleNamespace(data={}))
        payload = domain.environment_progress()
        self.assertEqual(payload['needed'], ['hf4-media', 'speech'])
        self.assertEqual(payload['total'], 2)
        self.assertEqual(payload['ready'], 0)
        self.assertEqual(payload['current'], 'hf4-media')
        self.assertEqual(payload['stage'], 'building')
        self.assertEqual(payload['mode'], 'auto')

    def test_ready_counts_only_built_environments(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        with patch('domains.engines.environments.profiles.python_for',
                   side_effect=lambda profile: None if profile == 'hf4-media'
                   else (_ for _ in ()).throw(EnvironmentUnavailable('未构建'))):
            domain.prewarm(SimpleNamespace(data={}))
        payload = domain.environment_progress()
        self.assertEqual(payload['ready'], 1)
        self.assertEqual(payload['missing'], ['speech'])
        self.assertEqual(payload['current'], 'speech')

    def test_no_requirements_is_idle_not_empty_screen(self):
        domain = make_domain()
        payload = domain.environment_progress()
        self.assertEqual(payload['needed'], [])
        self.assertEqual(payload['total'], 0)
        self.assertEqual(payload['stage'], 'idle')

    def test_failed_build_surfaces_failure_stage(self):
        domain = make_domain()
        domain.pipeline_registry_update(SimpleNamespace(data=snapshot()))
        domain.environment_plan_snapshot()
        domain.prewarm_profiles['speech'] = 'failed'
        payload = domain.environment_progress()
        self.assertEqual(payload['stage'], 'failed')
        self.assertEqual(payload['failed'], ['speech'])

    def test_progress_payload_is_not_sent_when_web_is_absent(self):
        domain = make_domain()   # loop=None：没有事件循环就不推，但不该抛错
        domain._notify_env_progress()
        self.assertIsNone(domain.env_progress_payload)


if __name__ == '__main__':
    unittest.main()
