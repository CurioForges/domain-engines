"""Execution-process settings snapshot, never exposed outside the engine domain."""
SETTINGS = {}
EVENT_SINK = None


def relay_event(event):
    """Relay nested Worker observations without importing another domain."""
    if event['event'] == 'log':
        from atelier_runtime import logger
        logger.reinject(event['record'])
    elif EVENT_SINK is not None:
        EVENT_SINK(event)
