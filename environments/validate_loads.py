"""Sequential real engine loading probe, executed from the lightweight host.

No inference is claimed by this probe. Composite/controller loads are labelled
separately; their component models must pass their own loading probes.
"""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import threading
import time
from domains.engines.control.catalog import discover
from domains.engines.environments.profiles import ROOT
from domains.engines.execution.worker_client import WorkerSession

COMPOSITES = {'CuratorEngine', 'DirectorEngine', 'NewsCollectEngine', 'CoverEngine', 'ImageGenEngine'}
REMOTE = {'LLMBaseEngine', 'LLMGeneralEngine', 'TranslationEngine', 'EmbeddingEngine'}


def gpu_snapshot():
    result = subprocess.run(['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits'],
                            capture_output=True, text=True, timeout=10)
    if result.returncode:
        raise RuntimeError('无法检查显存: ' + result.stderr)
    return {int(line.split(',')[0]): int(line.split(',')[1]) for line in result.stdout.splitlines()}


def probe(declaration, init, log, timeout):
    start = time.time()
    before = gpu_snapshot()
    ids = init.get('device_ids')
    if ids is not None:
        available = sum(before.get(i, 0) for i in ids)
    elif declaration.model_parallel or declaration.multi_stage:
        available = sum(before.values())
    elif isinstance(init.get('device_id'), int) and init['device_id'] >= 0:
        available = before.get(init['device_id'], 0)
    else:
        available = max(before.values(), default=0)
    if declaration.vram_gb and available < declaration.vram_gb * 1024:
        return {'engine': declaration.name, 'profile': declaration.env, 'init': init,
                'status': 'blocked_gpu_busy', 'gpu_before_mib': before,
                'error': f'实际空闲显存 {available} MiB 小于声明需求 {declaration.vram_gb} GiB'}
    cancelled = threading.Event()
    timer = threading.Timer(timeout, cancelled.set)
    timer.daemon = True
    row = {'engine': declaration.name, 'profile': declaration.env, 'init': init,
           'started_at': start, 'gpu_before_mib': before,
           'disk_free_bytes': shutil.disk_usage(ROOT).free}
    if row['disk_free_bytes'] < 5 * 1024**3:
        return {**row, 'status': 'blocked', 'error': '剩余磁盘不足 5 GiB，停止加载以保护服务'}
    def event(message):
        log.write(json.dumps(message, ensure_ascii=False) + '\n')
        log.flush()
    try:
        timer.start()
        with WorkerSession(declaration.env, cpu_only=declaration.cpu_only,
                           cancelled=cancelled.is_set, on_event=event) as session:
            row['worker_pid'] = session.process.pid
            loaded = session.request('open', engine=declaration.name, init=init)
            row.update(loaded)
            session.finish()
        row['status'] = 'controller_loaded' if declaration.name in COMPOSITES else 'loaded'
    except Exception as error:
        row.update(status='failed', error=str(error))
    finally:
        timer.cancel()
        row['duration_seconds'] = round(time.time() - start, 3)
        row['gpu_after_mib'] = gpu_snapshot()
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--engine', action='append')
    parser.add_argument('--timeout', type=int, default=600)
    parser.add_argument('--output', default='tmp/engine-env-migration/load-results.json')
    args = parser.parse_args()
    os.environ['GCP_MODELS_DIR'] = '/home/Architecture/checkpoints/'
    # First pass uses the shared weights already present; do not fill the disk with unbounded downloads.
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    catalog = discover()
    names = args.engine or [name for name in catalog if name not in REMOTE
                            and not catalog[name].deprecated] + sorted(REMOTE)
    output = ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in names:
        declaration = catalog[name]
        init = {'lang': 'en'} if name == 'SplitPredictorEngine' else {'device_ids': [0, 1]} if name == 'UITarsEngine' else {}
        print(f'LOAD {name} profile={declaration.env}', flush=True)
        with output.with_name(name + '.jsonl').open('a') as log:
            row = probe(declaration, init, log, args.timeout)
        rows.append(row)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2))
        print(name, row['status'], row.get('error', '')[:240], flush=True)
    return int(any(row['status'] == 'failed' for row in rows))


if __name__ == '__main__':
    raise SystemExit(main())
