"""Wait for physical GPUs 0 and 1, then run one independent OSPE Mask experiment."""
from datetime import datetime
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
CFG = 'tools/cfgs/hgsfusion/hgsfusion_vod_ospe_online_lite_mask_dedup.yaml'
DEVICES = (0, 1)


def log(message):
    print(datetime.now().isoformat(timespec='seconds'), message, flush=True)


def query(fields):
    result = subprocess.run(
        ['nvidia-smi', '--query-' + fields, '--format=csv,noheader,nounits'],
        check=True, capture_output=True, text=True, timeout=15)
    return [[v.strip() for v in row.split(',')] for row in result.stdout.splitlines() if row.strip()]


def idle_devices():
    stats = {int(i): (uuid, used, util) for i, uuid, used, util in
             query('gpu=index,uuid,memory.used,utilization.gpu')}
    busy = {uuid for uuid, pid in query('compute-apps=gpu_uuid,pid')}
    ids = []
    for i in DEVICES:
        uuid, used, util = stats[i]
        if not uuid.startswith('GPU-') or uuid in ids:
            raise ValueError('Invalid GPU UUID')
        if uuid in busy or not 0 <= int(used) <= 512 or not 0 <= int(util) <= 5:
            return ()
        ids.append(uuid)
    return tuple(ids)


def wait_for_pair():
    previous, count = (), 0
    while True:
        try:
            pair = idle_devices()
        except (OSError, subprocess.SubprocessError, ValueError, KeyError) as error:
            log(f'GPU query failed, retrying in 30 seconds: {error}')
            pair = ()
        count = (count + 1 if pair == previous else 1) if pair else 0
        previous = pair
        if count:
            log(f'GPUs 0 and 1 idle ({count}/3)')
        if count == 3:
            return pair
        time.sleep(30)


def main():
    os.chdir(ROOT)
    logs = ROOT / 'output/train_logs'
    logs.mkdir(parents=True, exist_ok=True)
    lock = (logs / 'ospe_mask_dedup_gpu01.lock').open('a')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('A Mask Dedup monitor or training run is already active.')
    os.set_inheritable(lock.fileno(), True)
    os.environ['PYTHONPATH'] = str(ROOT) + os.pathsep + os.environ.get('PYTHONPATH', '')
    os.environ['PYTHONUNBUFFERED'] = '1'
    tag = f'ospe_mask_dedup_2gpu_bs2_acc2_{datetime.now():%Y%m%d-%H%M%S}_{os.getpid()}'
    log(f'PID={os.getpid()} tag={tag} waiting for GPUs 0 and 1')
    config = Path(CFG).read_bytes()
    pair = wait_for_pair()
    if Path(CFG).read_bytes() != config:
        sys.exit('Experiment config changed while waiting. Restart the monitor.')
    # This PyTorch version only parses numeric ordinals. Keep UUIDs for
    # nvidia-smi process matching and use PCI order for CUDA enumeration.
    os.environ['CUDA_DEVICE_ORDER'] = 'PCI_BUS_ID'
    visible = ','.join(map(str, DEVICES))
    os.environ['CUDA_VISIBLE_DEVICES'] = visible
    import torch
    count = torch.cuda.device_count()
    if count != len(DEVICES) or not torch.cuda.is_available():
        sys.exit(f'CUDA check failed: CUDA_VISIBLE_DEVICES={visible}, '
                 f'PyTorch {torch.__version__} detected {count} GPUs. Training not started.')
    log(f'Starting {CFG} with CUDA_VISIBLE_DEVICES={visible}, devices={pair}, count={count}')
    os.execv(sys.executable, [
        sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=2',
        'tools/train.py', '--launcher', 'pytorch', '--cfg_file', CFG, '--extra_tag', tag,
        '--batch_size', '2', '--accumulation_steps', '2', '--workers', '4', '--epochs', '25',
        '--sync_bn', '--use_amp', '--fix_random_seed', '--eval_start_epoch', '15',
        '--eval_interval', '1',
    ])


if __name__ == '__main__':
    main()
