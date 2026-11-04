"""Execution ownership, queue cancellation and real isolated Worker exit tests."""
import asyncio
import threading
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock,Mock,patch
from domains.engines.execution.worker_client import WorkerSession
from domains.engines.execution.cancellation import Cancellation,ExecutionCancelled,execution_slot
from domains.engines.control.domain import EngineDomain


class WorkerFinishTests(unittest.TestCase):
    def session(self,code):
        worker=WorkerSession.__new__(WorkerSession)
        worker._closed=worker._pending=worker._finished=worker._release_ack=False
        worker.cancelled=lambda:False
        worker._exit_code=Mock(return_value=code)
        worker.close=Mock()
        worker.request=Mock()
        return worker

    def test_early_exit_even_zero_is_not_release_confirmation(self):
        for code in (0,7):
            worker=self.session(code)
            with self.assertRaisesRegex(RuntimeError,'退出码'):
                worker.finish()
            worker.request.assert_not_called()
            worker.close.assert_called_once()

    def test_unfinished_request_cannot_be_success(self):
        worker=self.session(None);worker._pending=True
        with self.assertRaisesRegex(RuntimeError,'未完成'):worker.finish()
        worker.close.assert_called_once()

    def test_nonzero_exit_after_release_is_rejected(self):
        worker=self.session(None);worker._job=None
        worker.process=SimpleNamespace(wait=Mock(return_value=9))
        with self.assertRaisesRegex(RuntimeError,'异常退出: 9'):worker.finish()
        worker.close.assert_called_once()

    def test_exit_detected_without_socket_eof(self):
        from unittest.mock import patch
        worker=self.session(None);worker._stage=Mock();worker._buffer=b''
        worker.request=WorkerSession.request.__get__(worker,WorkerSession)
        worker._channel=SimpleNamespace(sendall=Mock())
        worker._exit_code.side_effect=[None,5]
        with patch('select.select',return_value=([],[],[])):
            with self.assertRaisesRegex(RuntimeError,'退出码=5'):worker.request('infer')

    def test_real_worker_identity_release_and_exit(self):
        events=[]
        with WorkerSession('hf4-media',cpu_only=True,on_event=events.append) as worker:
            identity=worker.request('identity')
            self.assertEqual(identity['pid'],worker.worker_pid)
            worker.finish()
            self.assertEqual(worker._exit_code(),0)
            worker.finish()  # Explicit finish plus context exit is idempotent.
        phases=[event['stage'] for event in events if event['event']=='stage']
        self.assertIn('preparing_environment',phases)
        self.assertIn('release_confirmed',phases)
        self.assertEqual(phases[-1],'released')

    def test_real_worker_crash_is_detected_and_reaped(self):
        worker=WorkerSession('hf4-media',cpu_only=True)
        try:
            worker.request('identity')
            worker._job.close()  # This test's own isolated process tree only.
            with self.assertRaises((RuntimeError,ConnectionError,OSError)):
                worker.request('identity')
            with self.assertRaises(RuntimeError):worker.finish()
        finally:worker.close()


class QueueLifecycleTests(unittest.IsolatedAsyncioTestCase):
    async def test_running_cancellation_keeps_slot_until_worker_cleanup(self):
        domain=EngineDomain.__new__(EngineDomain)
        lock=asyncio.Lock();flag=Cancellation()
        entered=threading.Event();release=threading.Event()
        def run():
            entered.set()
            if not release.wait(3):raise RuntimeError('fixture cleanup gate timed out')
            raise RuntimeError('fixture worker cancelled')
        async def invoke():
            async with execution_slot(lock,flag):
                return await domain._run_worker(run,{'cancel':flag})
        task=asyncio.create_task(invoke())
        try:
            await asyncio.wait_for(asyncio.to_thread(entered.wait),1)
            task.cancel();await asyncio.sleep(.01)
            self.assertTrue(flag.is_set())
            self.assertTrue(lock.locked())
            self.assertFalse(task.done())
        finally:
            release.set()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertFalse(lock.locked())

    def domain(self):
        domain=EngineDomain.__new__(EngineDomain)
        domain.ready=True;domain.stopping=False;domain.execution=asyncio.Lock();domain.active={}
        domain.sessions={};domain.session_lock=asyncio.Lock()
        domain.data=SimpleNamespace(root=Path('data/engine-artifacts'))
        domain.sdk=SimpleNamespace(logger=Mock(),telemetry=Mock())
        domain.settings=AsyncMock(return_value={});domain.records=AsyncMock(return_value=[])
        domain.snapshots=[]
        async def save(call_id,record):domain.snapshots.append(dict(record))
        domain.save=save
        declaration=SimpleNamespace(name='FixtureEngine',handler='FixtureEngine',env='hf4-media',cpu_only=True)
        message=SimpleNamespace(data={},message_id='message',logical_id='logical',source_domain='pipelines')
        return domain,declaration,message

    async def test_actual_handler_queued_cancel_persists_terminal_state(self):
        domain,declaration,message=self.domain();await domain.execution.acquire()
        task=asyncio.create_task(domain.invoke(declaration,message))
        for _ in range(20):
            if domain.snapshots:break
            await asyncio.sleep(0)
        self.assertEqual(domain.snapshots[-1]['stage'],'queued')
        self.assertTrue(domain.cancel(SimpleNamespace(data={'call_id':'message'}))['cancel_requested'])
        with self.assertRaises(ExecutionCancelled):await asyncio.wait_for(task,1)
        self.assertEqual(domain.snapshots[-1]['status'],'cancelled')
        self.assertEqual(domain.snapshots[-1]['stage'],'cancelled')
        self.assertTrue(domain.execution.locked());domain.execution.release()
        self.assertFalse(domain.active)

    async def test_handler_does_not_succeed_when_release_fails(self):
        domain,declaration,message=self.domain()
        class Session:
            worker_pid=123
            def __init__(self,*args,on_event,**kwargs):self.event=on_event
            def __enter__(self):return self
            def __exit__(self,*args):pass
            def request(self,operation,**kwargs):
                self.event({'event':'stage','stage':'loading' if operation=='open' else 'inferring','stage_at':1,'worker_pid':123})
                return {'ok':True}
            def finish(self):raise RuntimeError('release failed')
        with patch('domains.engines.control.domain.WorkerSession',Session):
            with self.assertRaisesRegex(RuntimeError,'release failed'):await domain.invoke(declaration,message)
        self.assertEqual(domain.snapshots[-1]['status'],'failed')
        self.assertEqual(domain.snapshots[-1]['stage'],'failed')
        self.assertNotIn('succeeded',[record['status'] for record in domain.snapshots])
        self.assertEqual(domain.snapshots[-1]['worker_pid'],123)
        self.assertFalse(domain.execution.locked())

    async def test_queued_cancel_does_not_wait_for_or_unlock_active_work(self):
        lock=asyncio.Lock();await lock.acquire();flag=Cancellation()
        async def queued():
            async with execution_slot(lock,flag):self.fail('cancelled call acquired execution')
        task=asyncio.create_task(queued());await asyncio.sleep(0);flag.set()
        with self.assertRaises(ExecutionCancelled):await asyncio.wait_for(task,1)
        self.assertTrue(lock.locked());lock.release()
        async with execution_slot(lock,Cancellation()):self.assertTrue(lock.locked())
        self.assertFalse(lock.locked())

    async def test_cancel_racing_free_lock_does_not_leak_or_double_release(self):
        lock=asyncio.Lock();flag=Cancellation();flag.set()
        with self.assertRaises(ExecutionCancelled):
            async with execution_slot(lock,flag):self.fail('cancelled call entered')
        self.assertFalse(lock.locked())

    async def test_handler_cancellation_removes_lock_waiter(self):
        lock=asyncio.Lock();await lock.acquire()
        async def queued():
            async with execution_slot(lock,Cancellation()):pass
        task=asyncio.create_task(queued());await asyncio.sleep(0);task.cancel()
        with self.assertRaises(asyncio.CancelledError):await task
        self.assertTrue(lock.locked());lock.release()
        self.assertFalse(lock._waiters)

    async def test_stages_have_message_identity_and_authoritative_snapshot(self):
        domain=EngineDomain.__new__(EngineDomain)
        domain.sdk=SimpleNamespace(logger=Mock(),telemetry=Mock())
        domain.save=AsyncMock()
        record={'message_id':'message','logical_id':'logical','worker_pid':100}
        domain.active={'call':{'message_id':'message','logical_id':'logical','log_state':{'component':'Engine'}}}
        await domain._execution_stage('call',{'stage':'loading','stage_at':12,'worker_pid':200,'profile':'hf4-media'},record)
        self.assertEqual(record['worker_pid'],100)
        self.assertEqual(record['stage_worker_pid'],200)
        self.assertEqual(record['message_id'],'message')
        domain.save.assert_awaited_once()
        self.assertEqual(domain.sdk.telemetry.emit.call_args.args[0],'engines.execution')

    async def test_worker_stages_only_stream_progress_without_duplicate_lifecycles(self):
        for terminal in ('succeeded','failed','cancelled'):
            with self.subTest(terminal=terminal):
                domain=EngineDomain.__new__(EngineDomain)
                domain.sdk=SimpleNamespace(logger=Mock(),telemetry=Mock())
                domain.save=AsyncMock()
                domain.active={'call':{'message_id':'message','logical_id':'logical',
                                      'log_state':{'component':'Engine'}}}
                stages=['queued','preparing_environment','starting_worker','worker_ready','loading',terminal]
                for stage in stages:
                    await domain._execution_stage('call',{'stage':stage,'stage_at':12})
                domain.sdk.logger.phase.assert_not_called()
                domain.sdk.logger.info.assert_not_called()
                self.assertEqual(domain.sdk.logger.progress.call_count,len(stages))
                self.assertTrue(domain.sdk.logger.progress.call_args.kwargs['done'])
                self.assertEqual(domain.sdk.logger.progress.call_args.kwargs['key'],'worker:call')
                self.assertEqual(domain.sdk.telemetry.emit.call_count,len(stages))


if __name__=='__main__':unittest.main()
