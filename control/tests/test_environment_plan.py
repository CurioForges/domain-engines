"""环境规划：只有管线声明才决定建哪些环境，工具类处理器不产生环境。"""
import ast
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, '.')

from domains.engines.control import environment_plan as ep

PROFILES = ('hf4-media', 'speech', 'indextts', 'hf5-media',
            'flux-nunchaku', 'paddle-ocr', 'fara', 'ui-venus')

DECLARATIONS = {
    'DemucsEngine': SimpleNamespace(handler='DemucsEngine', env='hf4-media'),
    'WhisperEngine': SimpleNamespace(handler='WhisperEngine', env='hf4-media'),
    'IndexTTSEngine': SimpleNamespace(handler='IndexTTSEngine', env='indextts'),
    'LangIdEngine': SimpleNamespace(handler='LangIdEngine', env='speech'),
    'ImageGenEngine': SimpleNamespace(handler='ImageGenEngine', env='hf5-media'),
    'FaraEngine': SimpleNamespace(handler='FaraEngine', env='fara'),
    'UIVenusEngine': SimpleNamespace(handler='UIVenusEngine', env='ui-venus'),
}


def snapshot(required, pipeline='video_translate'):
    return {'owner_epoch': '8', 'revision': 3,
            'pipelines': [{'id': pipeline}],
            'engine_requirements': {'engines': list(required),
                                    'pipelines': {pipeline: list(required)}}}


class HandlerEnvironmentTests(unittest.TestCase):
    def test_mapping_and_object_declarations_agree(self):
        by_name = ep.handler_environments({name: item for name, item in DECLARATIONS.items()})
        by_object = ep.handler_environments(list(DECLARATIONS.values()))
        self.assertEqual(by_name, by_object)
        self.assertEqual(by_name['DemucsEngine'], 'hf4-media')

    def test_declaration_without_environment_is_skipped(self):
        catalog = {'DemucsEngine': SimpleNamespace(handler='DemucsEngine', env='hf4-media'),
                   'probe_media': SimpleNamespace(handler='probe_media', env='')}
        self.assertEqual(ep.handler_environments(catalog), {'DemucsEngine': 'hf4-media'})


class RequirementSourceTests(unittest.TestCase):
    def test_reads_engine_requirements(self):
        self.assertEqual(ep.requirements_by_pipeline(snapshot(['DemucsEngine', 'LangIdEngine'])),
                         {'video_translate': ('DemucsEngine', 'LangIdEngine')})

    def test_reads_declaration_field_when_requirements_absent(self):
        legacy = {'pipelines': [{'id': 'video_translate',
                                 'required_engines': ['DemucsEngine', 'LangIdEngine']}]}
        self.assertEqual(ep.requirements_by_pipeline(legacy),
                         {'video_translate': ('DemucsEngine', 'LangIdEngine')})

    def test_no_requirements_is_not_a_requirement(self):
        self.assertEqual(ep.requirements_by_pipeline({'pipelines': [{'id': 'video_translate'}]}), {})
        self.assertEqual(ep.requirements_by_pipeline(None), {})

    def test_declared_without_per_pipeline_detail(self):
        declared = {'engine_requirements': {'engines': ['DemucsEngine']}}
        self.assertEqual(ep.requirements_by_pipeline(declared), {'<declared>': ('DemucsEngine',)})


class PlanTests(unittest.TestCase):
    def test_only_declared_environments_are_needed(self):
        result = ep.plan(snapshot(['DemucsEngine', 'LangIdEngine', 'probe_media']),
                         ep.handler_environments(DECLARATIONS), PROFILES, ready=())
        self.assertEqual(result.needed, ('hf4-media', 'speech'))
        self.assertEqual(result.missing, ('hf4-media', 'speech'))
        self.assertEqual(result.skipped, ('indextts', 'hf5-media', 'flux-nunchaku',
                                          'paddle-ocr', 'fara', 'ui-venus'))
        self.assertEqual(result.unknown, ('probe_media',))
        self.assertTrue(result.has_requirements)

    def test_needed_follows_build_order_not_declaration_order(self):
        result = ep.plan(snapshot(['ImageGenEngine', 'LangIdEngine', 'DemucsEngine']),
                         ep.handler_environments(DECLARATIONS), PROFILES)
        self.assertEqual(result.needed, ('hf4-media', 'speech', 'hf5-media'))

    def test_ready_environments_are_not_missing(self):
        result = ep.plan(snapshot(['DemucsEngine', 'LangIdEngine']),
                         ep.handler_environments(DECLARATIONS), PROFILES,
                         ready=('hf4-media',))
        self.assertEqual(result.needed, ('hf4-media', 'speech'))
        self.assertEqual(result.missing, ('speech',))

    def test_no_requirement_plans_nothing(self):
        result = ep.plan({'pipelines': [{'id': 'video_translate'}]},
                         ep.handler_environments(DECLARATIONS), PROFILES)
        self.assertEqual(result.needed, ())
        self.assertFalse(result.has_requirements)
        self.assertIn('尚无管线声明需求', result.summary())

    def test_unknown_handler_is_reported_not_dropped_silently(self):
        result = ep.plan(snapshot(['DemucsEngine', 'NoSuchEngine', 'probe_media']),
                         ep.handler_environments(DECLARATIONS), PROFILES)
        self.assertEqual(result.needed, ('hf4-media',))
        self.assertEqual(result.unknown, ('NoSuchEngine', 'probe_media'))

    def test_summary_names_needed_and_skipped(self):
        text = ep.plan(snapshot(['DemucsEngine', 'LangIdEngine', 'ImageGenEngine',
                                 'IndexTTSEngine']),
                       ep.handler_environments(DECLARATIONS), PROFILES).summary()
        self.assertIn("'hf4-media', 'speech', 'indextts', 'hf5-media'", text)
        self.assertIn("'flux-nunchaku', 'paddle-ocr', 'fara', 'ui-venus'", text)

    def test_environment_outside_build_list_is_kept(self):
        catalog = dict(ep.handler_environments(DECLARATIONS))
        catalog['GhostEngine'] = 'ghost-env'
        result = ep.plan(snapshot(['GhostEngine']), catalog, PROFILES)
        self.assertEqual(result.needed, ('ghost-env',))


class ModeTests(unittest.TestCase):
    def test_default_is_declaration_driven(self):
        self.assertEqual(ep.mode({}), ep.MODE_AUTO)

    def test_static_switch_is_rollback(self):
        self.assertEqual(ep.mode({ep.MODE_ENV: 'static'}), ep.MODE_STATIC)
        self.assertEqual(ep.mode({ep.MODE_ENV: 'STATIC '}), ep.MODE_STATIC)
        self.assertEqual(ep.mode({ep.MODE_ENV: 'weird'}), ep.MODE_AUTO)
        self.assertEqual(os.environ.get(ep.MODE_ENV) or ep.MODE_AUTO, ep.mode())


class RealCatalogueTests(unittest.TestCase):
    """用真实引擎目录与真实管线声明验证映射，不引入管线代码。"""

    @staticmethod
    def _video_requirements():
        path = Path(__file__).resolve().parents[3] / 'pipelines' / 'definitions' / 'video' / 'pipeline.py'
        if not path.is_file():
            raise unittest.SkipTest('缺少 pipelines 定义，跳过真实映射校验')
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                    getattr(target, 'id', '') == 'REQUIRED_ENGINES' for target in node.targets):
                return tuple(ast.literal_eval(node.value))
        raise unittest.SkipTest('定义里没有 REQUIRED_ENGINES')

    def test_video_pipeline_needs_four_environments(self):
        from domains.engines.control.catalog import discover
        from domains.engines.environments.profiles import EXECUTION_PROFILES
        catalog = discover()
        environments = ep.handler_environments(catalog)
        required = self._video_requirements()
        result = ep.plan(snapshot(required), environments, EXECUTION_PROFILES)
        self.assertEqual(result.needed, ('hf4-media', 'speech', 'indextts', 'hf5-media'))
        self.assertEqual(result.skipped, ('flux-nunchaku', 'paddle-ocr', 'fara', 'ui-venus', 'h3'))
        self.assertEqual(len(required), 38)
        self.assertIn('probe_media', result.unknown)
        self.assertEqual(len(result.unknown), 22)


if __name__ == '__main__':
    unittest.main()
