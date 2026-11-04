"""Single-owner retry policy through real HTTP SDKs; no remote inference."""
import unittest
from unittest.mock import patch
import httpx
import ollama
from domains.engines.llm.client import LLMClient


class LLMRetryTests(unittest.TestCase):
    def client(self, statuses, headers=None, **options):
        seen=[]
        def respond(request):
            seen.append(request)
            status=statuses[min(len(seen)-1,len(statuses)-1)]
            if status != 200:
                return httpx.Response(status,headers=headers or {},json={'error':{'message':'fixture','type':'server_error'}})
            return httpx.Response(200,json={'choices':[{'index':0,'message':{'role':'assistant','content':'ok'}}]})
        original=httpx.Client
        class Client(original):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs,transport=httpx.MockTransport(respond))
        with patch('httpx.Client',Client):
            client=LLMClient('http://fixture.invalid/v1',**options)
        self.addCleanup(client.disconnect)
        return client,seen

    def test_504_retries_have_single_owner_and_exponential_waits(self):
        client,seen=self.client([504,504,200])
        waits=[]
        with patch.object(client,'_wait_retry',side_effect=waits.append),patch('random.uniform',side_effect=lambda a,b:b):
            self.assertEqual(client.chat('auto',[]),'ok')
        self.assertEqual(len(seen),3)
        self.assertEqual(waits,[2,4])
        self.assertEqual(client._client.max_retries,0)
        self.assertTrue(all(r.extensions['timeout']['read']<=300 for r in seen))

    def test_exhaustion_is_three_total_requests(self):
        client,seen=self.client([503])
        with patch.object(client,'_wait_retry'):
            with self.assertRaises(Exception) as error:client.chat('auto',[])
        self.assertEqual(error.exception.status_code,503)
        self.assertEqual(len(seen),3)

    def test_auth_and_bad_requests_are_not_retried(self):
        for status in (400,401,403,404,422):
            client,seen=self.client([status])
            with patch.object(client,'_wait_retry') as wait:
                with self.assertRaises(Exception):client.chat('auto',[])
                wait.assert_not_called()
            self.assertEqual(len(seen),1)

    def test_retry_after_and_budget(self):
        client,seen=self.client([429,200],headers={'Retry-After':'7'})
        with patch.object(client,'_wait_retry') as wait:
            self.assertEqual(client.chat('auto',[]),'ok')
            wait.assert_called_once_with(7)
        client,seen=self.client([429],headers={'Retry-After':'60'},retry_budget=5)
        with patch.object(client,'_wait_retry') as wait:
            with self.assertRaises(Exception) as error:client.chat('auto',[])
            self.assertEqual(error.exception.status_code,429)
            wait.assert_not_called()
        self.assertEqual(len(seen),1)

    def test_cancellation_stops_backoff(self):
        cancelled=[False]
        client,seen=self.client([504],cancelled=lambda:cancelled[0])
        def sleep(seconds):cancelled[0]=True
        with patch('time.sleep',side_effect=sleep):
            with self.assertRaisesRegex(RuntimeError,'cancelled'):client.chat('auto',[])
        self.assertEqual(len(seen),1)

    def test_native_lazy_start_retry_and_no_replay_after_output(self):
        client,_=self.client([200])
        calls=[]
        def native(**kwargs):
            calls.append(kwargs)
            if len(calls)==1:raise ollama.ResponseError('upstream',504)
            yield 'first'
            raise ollama.ResponseError('mid-stream',504)
        with patch.object(client,'_wait_retry') as wait:
            stream=client._native_call(native,stream=True)
            self.assertEqual(next(stream),'first')
            with self.assertRaises(ollama.ResponseError):next(stream)
            self.assertEqual(len(calls),2)
            wait.assert_called_once()

    def test_native_thinking_negotiation_is_not_a_network_retry(self):
        client,_=self.client([200])
        calls=[]
        def native(**kwargs):
            calls.append(kwargs['think'])
            if kwargs['think']:raise ollama.ResponseError('does not support thinking',400)
            return 'ok'
        with patch.object(client,'_wait_retry') as wait:
            self.assertEqual(client._native_call(native,think=True),'ok')
            wait.assert_not_called()
        self.assertEqual(calls,[True,False])

    def test_connection_failure_retries(self):
        client,_=self.client([200])
        calls=[]
        def operation():
            calls.append(1)
            if len(calls)==1:raise httpx.ConnectError('fixture')
            return 'ok'
        with patch.object(client,'_wait_retry'):
            self.assertEqual(client._call(operation),'ok')
        self.assertEqual(len(calls),2)

    def test_real_ollama_sdk_honors_retry_after(self):
        seen=[]
        def respond(request):
            seen.append(request.url.path)
            if request.url.path=='/api/tags':
                return httpx.Response(200,json={'models':[{'model':'fixture'}]})
            if seen.count('/api/chat')==1:
                return httpx.Response(503,headers={'Retry-After':'8'},json={'error':'busy'})
            return httpx.Response(200,json={'model':'fixture','message':{'role':'assistant','content':'ok'},'done':True})
        original=httpx.Client
        class Client(original):
            def __init__(self,*args,**kwargs):
                super().__init__(*args,**kwargs,transport=httpx.MockTransport(respond))
        with patch('httpx.Client',Client):
            client=LLMClient('http://127.0.0.1:1234')
        self.addCleanup(client.disconnect)
        self.assertTrue(client.native)
        with patch.object(client,'_wait_retry') as wait:
            self.assertEqual(client.chat('fixture',[]),'ok')
            wait.assert_called_once_with(8)
        self.assertEqual(seen,['/api/tags','/api/chat','/api/chat'])

    def test_budget_includes_time_spent_in_attempts(self):
        client,_=self.client([200],retry_budget=5)
        with patch('time.monotonic',side_effect=[0,0,6]):
            with self.assertRaisesRegex(TimeoutError,'budget exhausted'):
                client._call(lambda:'late result')

    def test_retry_after_http_date(self):
        from types import SimpleNamespace
        error=SimpleNamespace(response=SimpleNamespace(headers={'retry-after':'Thu, 01 Jan 1970 00:01:00 GMT'}))
        with patch('time.time',return_value=50):
            self.assertEqual(LLMClient._retry_after(error),10)


if __name__=='__main__':unittest.main()
