"""Five independent CPU DAgger students per completed compact SAC teacher."""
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

from paper_experiments.scripts.experiments.compact_dagger import protocol, read, write
from paper_experiments.scripts.experiments.queue_sac_cpu import physical_cpus, cpu_groups, include_siblings, allocate, worker_env

ROOT = Path(__file__).resolve().parents[3]
MODULE = 'paper_experiments.scripts.experiments.queue_cpu_distillation'
WORKER = 'paper_experiments.scripts.experiments.compact_dagger'
ENVS = ('inverted_pendulum', 'inverted_double_pendulum', 'hopper', 'walker2d_v5_friction',
        'halfcheetah', 'reacher', 'pusher', 'ant')
DEFAULT = ROOT / 'paper_experiments/artifacts/distillation/compact_cpu_five_students'


def selected_checkpoint(run, status):
    value = status.get('best_checkpoint') or read(run / 'best_checkpoint.json').get('checkpoint')
    if not value:
        raise ValueError(f'No selected teacher checkpoint: {run}')
    raw = Path(value)
    if not raw.is_absolute() and (run / raw).is_dir():
        return (run / raw).resolve()
    relocated = run / 'checkpoints' / raw.name
    if relocated.is_dir():
        return relocated.resolve()
    if raw.is_dir():
        return raw.resolve()
    raise FileNotFoundError(f'Teacher checkpoint missing: {raw}')


def digest_checkpoint(checkpoint):
    digest = hashlib.sha256()
    for path in sorted(checkpoint.rglob('*')):
        if path.is_file():
            digest.update(str(path.relative_to(checkpoint)).encode())
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1024*1024), b''):
                    digest.update(block)
    return digest.hexdigest()


def discover(roots, environments=ENVS, architectures=('32', '16x16'), teacher_seeds=None):
    """Accept raw SAC queue roots, exported manifests, or individual teacher runs."""
    found, skipped = {}, []
    for root in roots:
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(root)
        manifest = read(root / 'manifest.json')
        if manifest.get('schema_version') == 1 and 'entries' in manifest:
            runs = [root / entry['run'] for entry in manifest['entries']]
        else:
            paths = set(root.glob('runs/*/seed_*/status.json')) | set(root.glob('runs/*/status.json'))
            if (root / 'status.json').is_file():
                paths.add(root / 'status.json')
            runs = [path.parent for path in sorted(paths)]
        for run in runs:
            status = read(run / 'status.json')
            training, model = read(run / 'training_config.json'), read(run / 'model_config.json')
            if not training or not model:
                continue
            env = training.get('env_name')
            if env not in environments or env == 'swimmer':
                continue
            if status.get('status') != 'complete':
                skipped.append(dict(run=str(run), reason=status.get('status', 'unknown')))
                continue
            layers = model.get('hidden_layer_sizes')
            if layers not in ([32], [16, 16]):
                continue
            arch = '32' if layers == [32] else '16x16'
            if arch not in architectures:
                continue
            seed = int(training['seed'])
            if teacher_seeds is not None and seed not in teacher_seeds:
                continue
            checkpoint = selected_checkpoint(run, status)
            cp_training, cp_model = read(checkpoint / 'training_config.json'), read(checkpoint / 'model_config.json')
            if cp_training.get('seed') != seed or cp_model.get('hidden_layer_sizes') != layers or cp_model.get('env_name') != env:
                raise ValueError(f'Teacher run/checkpoint metadata mismatch: {run}')
            if cp_model.get('algorithm', 'sac') != 'sac':
                raise ValueError(f'SAC teacher required: {run}')
            if cp_model.get('backend') != 'generalized':
                raise ValueError(f'Unsupported environment backend: {run}')
            portable = (checkpoint / 'inference.msgpack').is_file()
            if not portable and not (checkpoint / 'training_state').is_dir():
                raise ValueError(f'Teacher weights missing: {checkpoint}')
            job = dict(environment=env, architecture=arch, teacher_seed=seed, teacher_checkpoint=str(checkpoint),
                       teacher_sha256=digest_checkpoint(checkpoint), episode_length=cp_training['episode_length'])
            key = env, arch, seed
            if key in found and found[key] != job:
                raise ValueError(f'Duplicate teacher {key}; supply either the raw run or its export, not both')
            found[key] = job
    order = {env: i for i, env in enumerate(ENVS)}
    teachers = sorted(found.values(), key=lambda j: (order[j['environment']], j['architecture'], j['teacher_seed']))
    if not teachers:
        raise ValueError('No completed matching teachers found (Swimmer and Humanoid are excluded)')
    return teachers, skipped


def make_jobs(teachers, seeds, output, smoke=False, use_cmaes=True):
    jobs = []
    # Student-seed-major: produce one result for every teacher before seed 1.
    for seed in seeds:
        for teacher in teachers:
            folder = output / teacher['environment'] / teacher['architecture'] / f"teacher_seed_{teacher['teacher_seed']}" / f'student_seed_{seed}'
            jobs.append(dict(output=str(folder), config=protocol(teacher, smoke, seed=seed, platform='cpu', use_cmaes=use_cmaes)))
    return jobs


def run_queue(output, jobs, slots, retries):
    lock = (output / 'queue.lock').open('a')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    completed, pending = [], []
    for job in jobs:
        folder = Path(job['output']); cp = folder / 'config.json'
        if cp.exists() and read(cp) != job['config']:
            raise ValueError(f'Existing worker configuration differs: {folder}')
        if read(folder / 'status.json').get('status') == 'complete':
            completed.append(job['output'])
        else:
            pending.append((job, 0))
    active, failures = {}, []
    stopping = False
    state = dict(status='running', supervisor_pid=os.getpid(), total_jobs=len(jobs), started_at=time.time())
    def stop(signum, frame):
        nonlocal stopping
        stopping = True
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    def update():
        state.update(heartbeat=time.time(), completed=completed, failed=failures,
                     pending=[j['output'] for j, attempt in pending],
                     running=[dict(output=j['output'], pid=p.pid, attempt=attempt+1, cpus=slots[slot],
                                   phase=read(Path(j['output'])/'status.json').get('phase'))
                              for slot, (p, j, attempt, log) in active.items()])
        write(output / 'queue_status.json', state)
    try:
        while pending or active:
            if stopping:
                break
            for slot, cpus in enumerate(slots):
                if slot in active or not pending:
                    continue
                job, attempt = pending.pop(0)
                folder = Path(job['output']); folder.mkdir(parents=True, exist_ok=True)
                write(folder / 'config.json', job['config'])
                log = (folder / 'worker.log').open('a')
                log.write(f'\nLaunch {time.time()}, attempt {attempt+1}, CPUs {cpus}\n'); log.flush()
                command = [sys.executable, '-u', '-m', WORKER, '--config', str(folder/'config.json'),
                           '--output', str(folder), '--cpu-list', ','.join(map(str, cpus))]
                try:
                    child = subprocess.Popen(command, cwd=ROOT, env=worker_env(len(cpus)), stdin=subprocess.DEVNULL,
                                             stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                except Exception:
                    log.close()
                    raise
                active[slot] = child, job, attempt, log
            for slot, (child, job, attempt, log) in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                log.close(); del active[slot]
                if code == 0 and read(Path(job['output'])/'status.json').get('status') == 'complete':
                    completed.append(job['output'])
                elif attempt < retries:
                    pending.append((job, attempt+1))
                else:
                    failures.append(dict(output=job['output'], exit_code=code, attempts=attempt+1))
            update()
            if active:
                time.sleep(5)
        state['status'] = 'interrupted' if stopping else 'complete_with_failures' if failures else 'complete'
    except Exception as error:
        state.update(status='failed', error=repr(error))
        raise
    finally:
        for child, _, _, _ in active.values():
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
        for child, job, attempt, log in active.values():
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL); child.wait()
            log.close()
            pending.insert(0, (job, attempt))
        active.clear()
        state['finished_at'] = time.time()
        update()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--teacher-root', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path, default=DEFAULT)
    parser.add_argument('--student-seeds', type=int, nargs='+', default=[0,1,2,3,4])
    parser.add_argument('--teacher-seeds', type=int, nargs='+')
    parser.add_argument('--environments', choices=ENVS, nargs='+', default=list(ENVS))
    parser.add_argument('--architectures', choices=['32','16x16'], nargs='+', default=['32','16x16'])
    parser.add_argument('--cores', type=int, default=18, help='Maximum physical cores')
    parser.add_argument('--cores-per-worker', type=int, default=3)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--use-smt', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--cmaes', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--retries', type=int, default=1)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--run', action='store_true', help='Default: preview only, no workers')
    parser.add_argument('--detach', action='store_true', help='Disconnect-safe supervisor and file logs')
    args = parser.parse_args()
    if args.cores < 1 or args.retries < 0:
        parser.error('Invalid resource/retry count')
    for label, values in [('student seeds',args.student_seeds), ('teacher seeds',args.teacher_seeds or []),
                          ('environments', args.environments), ('architectures', args.architectures)]:
        if len(set(values)) != len(values):
            parser.error(f'Duplicate {label}')
    if any(seed < 0 for seed in args.student_seeds + (args.teacher_seeds or [])):
        parser.error('Seeds must be nonnegative')
    output = args.output.resolve()
    if args.smoke:
        output = output / 'smoke'
    teachers, skipped = discover(args.teacher_root, args.environments, args.architectures, args.teacher_seeds)
    jobs = make_jobs(teachers, args.student_seeds, output, args.smoke, args.cmaes)
    slots = allocate(physical_cpus()[:args.cores], args.cores_per_worker, args.workers)
    if args.use_smt:
        slots = include_siblings(slots, cpu_groups())
    identity = dict(schema_version=1, jobs=jobs, excluded=['swimmer','humanoid'])
    plan = dict(**identity, cpu_slots=slots, retries=args.retries, skipped_teachers=skipped)
    print(json.dumps(dict(teachers=len(teachers), student_seeds=args.student_seeds, total_students=len(jobs),
                         workers=min(len(slots),len(jobs)), cpu_slots=slots, output=str(output),
                         excluded=identity['excluded'], skipped=skipped,
                         selected_teachers=[{k:j[k] for k in ('environment','architecture','teacher_seed')} for j in teachers]),indent=2),flush=True)
    if not args.run:
        return
    import importlib.util
    missing = [name for name in ('jax', 'brax', 'flax', 'optax', 'qdax', 'genepax')
               if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError(f'Missing dependencies: {missing}. Follow paper_experiments/docs/CPU_DAGGER.md before launching.')
    output.mkdir(parents=True, exist_ok=True)
    # Lock plan creation too; --detach releases this before its supervisor starts.
    with (output/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        previous = read(output/'plan.json')
        if previous and any(previous.get(k) != v for k,v in identity.items()):
            raise ValueError('Scientific plan changed; use a different --output')
        write(output/'plan.json',plan)
    if args.detach:
        command = [sys.executable,'-u','-m',MODULE]+[arg for arg in sys.argv[1:] if arg!='--detach']
        with (output/'supervisor.log').open('a') as log:
            child = subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        write(output/'launch.json',dict(pid=child.pid,command=command,time=time.time()))
        print(f'Detached supervisor PID {child.pid}',flush=True)
    else:
        run_queue(output,jobs,slots,args.retries)


if __name__ == '__main__':
    main()
