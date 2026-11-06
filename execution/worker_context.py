"""Execution-process settings snapshot, never exposed outside the engine domain."""
import logging

logger = logging.getLogger(__name__)

SETTINGS = {}
EVENT_SINK = None


def relay_event(event):
    """Relay nested Worker observations without importing another domain."""
    if event['event'] == 'log':
        record = dict(event.get('record') or {})
        message = str(record.get('message') or '')
        level = str(record.get('level') or 'info').upper()
        levelno = {'DEBUG': 10, 'INFO': 20, 'WARNING': 30, 'ERROR': 40, 'CRITICAL': 50}.get(level, 20)
        extra = {key: record[key] for key in ('layer', 'component', 'phase') if record.get(key)}
        for key in ('ephemeral', 'console_only', 'key', 'frac', 'waiting', 'done', 'state'):
            if key in record:
                extra[key] = record[key]
        logger.log(levelno, message, extra=extra)
    elif EVENT_SINK is not None:
        EVENT_SINK(event)
