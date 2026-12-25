import types
import unittest
from domains.engines.control.domain import EngineDomain


class AuditPages:
    def __init__(self, pages):
        self.pages = iter(pages)
        self.calls = []

    async def storage_query(self, **kwargs):
        self.calls.append(kwargs)
        return next(self.pages)


def domain_with(*pages):
    domain = EngineDomain.__new__(EngineDomain)
    domain.sdk = AuditPages(pages)
    domain.active = {}
    return domain


class AuditPaginationTests(unittest.IsolatedAsyncioTestCase):
    async def test_all_records_and_original_filter_across_pages(self):
        def page(start, end, cursor):
            return {'items': [{'data': {'call_id': str(i)}} for i in range(start, end)],
                    'has_more': cursor is not None, 'next_cursor': cursor}
        domain = domain_with(page(0, 1000, 'page1'), page(1000, 2000, 'page2'), page(2000, 2101, None))
        result = await domain.records(filter={'job_id': 'job'})
        self.assertEqual([item['call_id'] for item in result], [str(i) for i in range(2101)])
        base = {'category': 'engines_invocations', 'page': True, 'filter': {'job_id': 'job'}}
        self.assertEqual(domain.sdk.calls, [base, {**base, 'cursor': 'page1'}, {**base, 'cursor': 'page2'}])

    async def test_log_state_returns_metadata_only_and_live_slot(self):
        domain = domain_with(
            {'items': [{'data': {'call_id': 'a', 'engine': 'test', 'input': 'payload', 'output': 'payload'}}],
             'has_more': True, 'next_cursor': 'next'},
            {'items': [{'data': {'call_id': 'b', 'status': 'completed', 'output': 'payload'}}],
             'has_more': False, 'next_cursor': None})
        result = await domain.inspect(types.SimpleNamespace(data={'log_state': True}))
        self.assertEqual(result['invocations'], [{'call_id': 'a', 'engine': 'test'}, {'call_id': 'b', 'status': 'completed'}])
        self.assertEqual(result['slot']['state'], 'idle')
        self.assertEqual(result['executions'], [])
        self.assertEqual(len(domain.sdk.calls), 2)

    async def test_empty_history(self):
        domain = domain_with({'items': [], 'has_more': False, 'next_cursor': None})
        self.assertEqual(await domain.records(), [])
        self.assertEqual(domain.sdk.calls, [{'category': 'engines_invocations', 'page': True}])
