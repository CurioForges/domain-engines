"""One cancellation flag for async queue admission and synchronous Workers."""
import asyncio
import threading
from contextlib import asynccontextmanager


class ExecutionCancelled(RuntimeError):
    pass


class Cancellation:
    def __init__(self):
        self._flag = threading.Event()
        self._waiter = None
        self._loop = None

    def is_set(self):
        return self._flag.is_set()

    def set(self):
        self._flag.set()
        if self._loop is not None and not self._loop.is_closed():
            self._loop.call_soon_threadsafe(self._waiter.set)

    async def wait(self):
        self._waiter = asyncio.Event()
        self._loop = asyncio.get_running_loop()
        if self.is_set():
            self._waiter.set()
        await self._waiter.wait()


@asynccontextmanager
async def execution_slot(lock, cancellation):
    """Cancel a queued call without releasing another invocation's lock."""
    acquiring = asyncio.create_task(lock.acquire())
    cancelled = asyncio.create_task(cancellation.wait())
    try:
        await asyncio.wait((acquiring, cancelled), return_when=asyncio.FIRST_COMPLETED)
        if cancellation.is_set():
            raise ExecutionCancelled('排队中的引擎调用已取消')
        await acquiring
        yield
    finally:
        if not acquiring.done():
            acquiring.cancel()
        cancelled.cancel()
        await asyncio.gather(acquiring, cancelled, return_exceptions=True)
        if not acquiring.cancelled() and acquiring.exception() is None and acquiring.result():
            lock.release()
