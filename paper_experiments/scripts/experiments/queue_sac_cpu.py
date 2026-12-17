"""Run independent compact SAC teacher seeds on disjoint Linux CPU cores."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
CONFIGS = ROOT / 'paper_experiments/configs/compact_sac_cpu'
MODULE = 'paper_experiments.scripts.experiments.queue_sac_cpu'
ENVS = ('inverted_pendulum', 'inverted_double_pendulum', 'hopper',
        'walker2d_v5_friction', 'halfcheetah', 'reacher', 'swimmer', 'pusher', 'ant')


def cpu_groups():
    """Allowed hardware threads grouped by reported physical core."""
    cores = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology = Path(f'/sys/devices/system/cpu/cpu{cpu}/topology')
        try:
            key = tuple((topology / name).read_text().strip()
                        for name in ('physical_package_id', 'core_id'))
        except OSError:
            key = (str(cpu),)
        cores.setdefault(key, []).append(cpu)
    return list(cores.values())


def physical_cpus():
    """One allowed logical CPU per physical core, respecting inherited affinity."""
    return [group[0] for group in cpu_groups()]


def include_siblings(slots, groups):
    """Expand each core allocation without sharing a core across workers."""
    by_representative = {group[0]: group for group in groups}
    return [[thread for cpu in slot for thread in by_representative[cpu]] for slot in slots]


def allocate(cpus, cores_per_worker, workers):
    if cores_per_worker < 1 or workers < 1 or len(cpus) < cores_per_worker:
        raise ValueError('Need positive workers and enough available cores per worker')
    count = min(workers, len(cpus) // cores_per_worker)
    return [cpus[i * cores_per_worker:(i + 1) * cores_per_worker] for i in range(count)]


def jobs(environments, seeds, architecture, root):
    return [dict(environment=env, seed=seed, architecture=architecture,
                 output=str(root / 'runs' / env / f'seed_{seed}'))
            for seed in seeds for env in environments]


def write(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def complete(path):
    status = path / 'status.json'
    return status.exists() and json.loads(status.read_text()).get('status') == 'complete'


def worker_env(cores):
    env = dict(os.environ)
    env.update(JAX_PLATFORMS='cpu', CUDA_VISIBLE_DEVICES='',
               XLA_FLAGS='--xla_force_host_platform_device_count=1',
               JAX_ENABLE_X64='false', PYTHONUNBUFFERED='1')
    # Affinity bounds XLA's CPU pools too; BLAS stays serial to avoid nested pools.
    env.update(OMP_NUM_THREADS=str(cores), OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1',
               TF_NUM_INTRAOP_THREADS=str(cores), TF_NUM_INTEROP_THREADS='1')
    return env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='store_true', help='Without this, print the plan only')
    parser.add_argument('--architecture', choices=('16x16', '32'), default='16x16')
    parser.add_argument('--seeds', type=int, nargs='+', default=[4, 5, 6, 7])
    parser.add_argument('--environments', choices=ENVS, nargs='+', default=list(ENVS))
    parser.add_argument('--cores', type=int, default=36, help='Maximum physical cores to use')
    parser.add_argument('--cores-per-worker', type=int, default=4)
    parser.add_argument('--use-smt', action='store_true',
                        help='Use every allowed hardware thread of each allocated physical core; core counts remain physical')
    parser.add_argument('--workers', type=int, default=9, help='Maximum concurrent environment/seed jobs')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--smoke', action='store_true', help='Tiny end-to-end runs, in separate smoke output')
    parser.add_argument('--worker-job', help=argparse.SUPPRESS)
    parser.add_argument('--cpu-list', help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker_job:
        os.sched_setaffinity(0, {int(c) for c in args.cpu_list.split(',')})
        # Do not import numerical libraries before setting affinity and environment.
        from paper_experiments.scripts.experiments.train_sac_actor32_suite import worker
        job = json.loads(args.worker_job)
        worker(job['environment'], args.smoke, output=job['output'],
               source=CONFIGS / job['environment'], seed=job['seed'],
               hidden_layers=[16, 16] if job['architecture'] == '16x16' else [32], platform='cpu')
        return
    if args.cores < 1 or len(set(args.seeds)) != len(args.seeds) or min(args.seeds) < 0:
        parser.error('Use positive core count and distinct nonnegative seeds')
    if len(set(args.environments)) != len(args.environments):
        parser.error('Environment names must be distinct')
    root = (args.output or ROOT / 'paper_experiments/artifacts/expert_models' /
            f'sac_actor{args.architecture}_cpu_multiseed').resolve()
    if args.smoke:
        root = root / 'smoke'
    slots = allocate(physical_cpus()[:args.cores], args.cores_per_worker, args.workers)
    if args.use_smt:
        slots = include_siblings(slots, cpu_groups())
    queue = jobs(args.environments, args.seeds, args.architecture, root)
    configs = {env: {name: hashlib.sha256((CONFIGS / env / name).read_bytes()).hexdigest()
                    for name in ('model_config.json', 'training_config.json')}
               for env in args.environments}
    identity = dict(jobs=queue, smoke=args.smoke, configuration_hashes=configs)
    plan = dict(**identity, cpu_slots=slots, workers=len(slots), use_smt=args.use_smt, output=str(root))
    print(json.dumps(plan, indent=2), flush=True)
    if not args.run:
        return
    root.mkdir(parents=True, exist_ok=True)
    lock = (root / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    plan_path = root / 'plan.json'
    if plan_path.exists():
        old = json.loads(plan_path.read_text())
        if any(old[key] != value for key, value in identity.items()):
            raise RuntimeError('Existing queue has different jobs/configs. Choose a new --output.')
    # Never overwrite interrupted runs: their replay buffers cannot be resumed exactly.
    incomplete = [job['output'] for job in queue
                  if Path(job['output']).exists() and not complete(Path(job['output']))]
    if incomplete:
        raise RuntimeError('Archive these incomplete run directories before restarting: ' + ', '.join(incomplete))
    write(plan_path, plan)
    pending = [job for job in queue if not complete(Path(job['output']))]
    finished = [job for job in queue if complete(Path(job['output']))]
    failed, active = [], {}
    (root / 'logs').mkdir(exist_ok=True)
    stopping = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)

    def status(state):
        write(root / 'queue_status.json', dict(status=state, supervisor_pid=os.getpid(),
              updated_at=time.time(), completed=finished, failed=failed, pending=pending,
              running=[dict(**job, pid=child.pid, cpus=slots[slot])
                       for slot, (child, job, log) in active.items()]))
    try:
        while pending or active:
            if stopping:
                break
            for slot, cpus in enumerate(slots):
                if slot in active or not pending:
                    continue
                job = pending.pop(0)
                log = (root / 'logs' / f"{job['environment']}_seed_{job['seed']}.log").open('a')
                command = [sys.executable, '-u', '-m', MODULE, '--worker-job', json.dumps(job),
                           '--cpu-list', ','.join(map(str, cpus))]
                if args.smoke:
                    command.append('--smoke')
                child = subprocess.Popen(command, cwd=ROOT, env=worker_env(len(cpus)),
                                         stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                active[slot] = child, job, log
            for slot, (child, job, log) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close()
                if code == 0 and complete(Path(job['output'])):
                    finished.append(job)
                else:
                    failed.append(dict(**job, exit_code=code))
                del active[slot]
            status('running')
            if active:
                time.sleep(2)
    finally:
        for child, _, _ in active.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child, _, log in active.values():
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
            log.close()
        status('interrupted' if active or stopping else 'failed' if failed else 'complete')
    if stopping or failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
