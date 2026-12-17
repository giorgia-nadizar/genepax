"""Resumable whole-policy uniform DAgger, followed by conditional readout CMA-ES."""
import argparse
import hashlib
import json
from pathlib import Path
import pickle
import time


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def matches(student, teacher):
    import math
    return math.isfinite(student) and math.isfinite(teacher) and student >= teacher


def protocol(job, smoke=False, *, seed=0, platform='gpu', use_cmaes=True):
    if seed < 0 or platform not in ('cpu', 'gpu'):
        raise ValueError('Invalid student seed or platform')
    config = dict(job=job, seed=seed, algorithm='uniform DAgger', features=16, nodes=50,
                iterations=2 if smoke else 10, generations=2 if smoke else 100,
                population=4 if smoke else 100, selection_episodes=2 if smoke else 10,
                gate_episodes=4 if smoke else 100, test_episodes=4 if smoke else 100,
                bootstrap_rows=64 if smoke else 10000, train_fraction=.8,
                collection_episodes=2 if smoke else 20,
                horizon=8 if smoke else job['episode_length'],
                cma_generations=2 if smoke else 200, cma_population=4 if smoke else 32,
                cma_action_rms=.02, smoke=smoke,
                selection_seed=90000, validation_seed=6200000, test_seed=6300000,
                bootstrap_seed=7100000, collection_seed=7200000,
                stopping='Student mean >= teacher mean on identical fixed validation resets; no tolerance',
                evaluation='Validation is used for stopping/selection; separate test episodes never select policies',
                replay='Aggregate all student-visited states; teacher labels; uniform weights; refit from scratch')
    # Preserve the existing GPU seed-0 protocol for exact checkpoint resumption.
    if platform != 'gpu':
        config['platform'] = platform
    if not use_cmaes:
        config['use_cmaes'] = False
    config['bootstrap_seed'] += seed * 1000000
    config['collection_seed'] += seed * 1000000
    return config


def run(config, output):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from distillation.fit_feature_imitation import (
        make_feature_cgp, fit_feature_imitation, feature_policy_action, feature_policy_mse,
        sanitize_features)
    from distillation.networks.sac_utils import load_sac_actor
    from distillation.rollouts import rollout, masked_return, valid_transition_mask
    from distillation.policy_refinement.readout_ars import atomic_pickle
    from paper_experiments.scripts.experiments.train_sac_actor32_suite import make_environment
    platform = config.get('platform', 'gpu')
    if jax.default_backend() != platform:
        raise RuntimeError(f'{platform} backend required; got {jax.default_backend()}')
    output.mkdir(parents=True, exist_ok=True)
    if read(output / 'status.json').get('status') == 'complete':
        return
    cp = output / 'config.json'
    if cp.exists() and read(cp) != config:
        raise ValueError('Run configuration changed')
    write(cp, config)
    import importlib.metadata
    write(output / 'runtime.json', dict(platform=jax.default_backend(), devices=[str(d) for d in jax.devices()],
          versions={name: importlib.metadata.version(name) for name in ('jax', 'jaxlib', 'brax', 'numpy', 'qdax')},
          attempt_started_at=time.time()))
    job = config['job']
    teacher, model = load_sac_actor(job['teacher_checkpoint'])
    expected = [32] if job['architecture'] == '32' else [16, 16]
    if model['hidden_layer_sizes'] != expected:
        raise ValueError('Teacher architecture mismatch')
    env = make_environment(job['environment'])
    cgp = make_feature_cgp(env.observation_size, env.action_size, config['features'], config['nodes'])
    horizon = config['horizon']
    validation = np.arange(config['validation_seed'], config['validation_seed'] + config['gate_episodes'])
    tests = np.arange(config['test_seed'], config['test_seed'] + config['test_episodes'])
    started = time.time()

    def phase(name, **extra):
        write(output / 'status.json', dict(status='running', phase=name, updated_at=time.time(),
                                         elapsed_this_attempt=time.time()-started, **extra))
        print(name, extra, flush=True)

    def charge(kind, episodes):
        with (output / 'interactions.jsonl').open('a') as f:
            f.write(json.dumps(dict(kind=kind, episodes=int(episodes), simulator_steps=int(episodes)*horizon,
                                   timestamp=time.time()))+'\n')

    def save_npz(path, **arrays):
        temp = path.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f, **arrays)
        temp.replace(path)

    def evaluate_teacher(seed):
        def action(obs, key, step):
            value = teacher(obs, key)[0]
            return value, value
        _, _, rewards, dones = rollout(env, jax.random.key(seed), action, horizon)
        return masked_return(rewards, dones)

    def evaluate_student(policy, seed):
        def action(obs, key, step):
            value = feature_policy_action(policy, cgp, obs)
            return value, value
        _, _, rewards, dones = rollout(env, jax.random.key(seed), action, horizon)
        return masked_return(rewards, dones)

    teacher_batch = jax.jit(jax.vmap(evaluate_teacher))
    student_batch = jax.jit(jax.vmap(jax.vmap(evaluate_student, in_axes=(None, 0)), in_axes=(0, None)))

    def teacher_returns(seeds, kind):
        result = np.concatenate([np.asarray(teacher_batch(jnp.asarray(seeds[i:i+10])))
                                 for i in range(0, len(seeds), 10)])
        charge(kind, len(seeds))
        if not np.isfinite(result).all():
            raise ValueError('Nonfinite teacher evaluation')
        return result

    def student_returns(policies, seeds, kind):
        count = jax.tree.leaves(policies)[0].shape[0]
        chunks = []
        for start in range(0, count, 4):
            chunk = jax.tree.map(lambda x: x[start:start+4], policies)
            chunks.append(np.concatenate([np.asarray(student_batch(chunk, jnp.asarray(seeds[i:i+10])))
                                          for i in range(0, len(seeds), 10)], axis=1))
        charge(kind, count*len(seeds))
        return np.concatenate(chunks)

    def singleton(policy):
        return jax.tree.map(lambda x: jnp.asarray(x)[None], policy)

    teacher_file = output / 'teacher_evaluation.json'
    if not teacher_file.exists():
        phase('teacher_evaluation')
        vr = teacher_returns(validation, 'teacher_validation')
        tr = teacher_returns(tests, 'teacher_test')
        write(teacher_file, dict(validation_mean=float(vr.mean()), validation_returns=vr.tolist(),
              validation_seeds=validation.tolist(), test_mean=float(tr.mean()), test_returns=tr.tolist(),
              test_seeds=tests.tolist(), episode_length=horizon))
    target = read(teacher_file)['validation_mean']

    def collect(policy, seeds, teacher_only=False):
        def one(seed):
            def action(obs, key, step):
                label = teacher(obs, key)[0]
                value = label if teacher_only else feature_policy_action(policy, cgp, obs)
                return value, label
            X, y, rewards, dones = rollout(env, jax.random.key(seed), action, horizon)
            finite = jnp.isfinite(X).all(axis=1) & jnp.isfinite(y).all(axis=1)
            mask = (valid_transition_mask(dones) > 0) & (jnp.cumprod(finite.astype(jnp.int32)) > 0)
            return X, y, mask
        batch = jax.jit(jax.vmap(one))
        xs, ys = [], []
        for start in range(0, len(seeds), 10):
            X, y, valid = map(np.asarray, batch(jnp.asarray(seeds[start:start+10])))
            xs.append(X[valid]); ys.append(y[valid])
        charge('teacher_bootstrap' if teacher_only else 'dagger_collection', len(seeds))
        return np.concatenate(xs), np.concatenate(ys)

    bootstrap = output / 'initial_dataset.npz'
    if not bootstrap.exists():
        phase('bootstrap')
        batches = output / 'bootstrap_batches'
        batches.mkdir(exist_ok=True)
        xs, ys = [], []
        # At least 60k simulator steps in the full bootstrap, as in prior suites.
        minimum = config['bootstrap_rows'] if config['smoke'] else 60000
        batch_id = 0
        while sum(len(x) for x in xs) < config['bootstrap_rows'] or batch_id*10*horizon < minimum:
            path = batches / f'{batch_id:04d}.npz'
            if not path.exists():
                X, y = collect(None, config['bootstrap_seed']+batch_id*10+np.arange(10), True)
                save_npz(path, X=X, y=y)
            with np.load(path) as data:
                xs.append(data['X']); ys.append(data['y'])
            batch_id += 1
            if batch_id > 10000:
                raise RuntimeError('Insufficient valid teacher samples')
        X, y = np.concatenate(xs), np.concatenate(ys)
        ids = np.random.default_rng(config['seed']).permutation(len(X))[:config['bootstrap_rows']]
        n = int(config['train_fraction']*len(ids))
        save_npz(bootstrap, X=X[ids[:n]], y=y[ids[:n]], test_X=X[ids[n:]], test_y=y[ids[n:]])
    with np.load(bootstrap) as data:
        X, y, test_X, test_y = [data[k].copy() for k in ('X', 'y', 'test_X', 'test_y')]
    best = None
    history = []
    for iteration in range(config['iterations']):
        folder = output / 'dagger' / f'iteration_{iteration}'
        folder.mkdir(parents=True, exist_ok=True)
        phase('dagger_fit', iteration=iteration, dataset_rows=len(X))
        fit_file = folder / 'fit.pickle'
        if fit_file.exists():
            fit = pickle.loads(fit_file.read_bytes())
        else:
            fit = fit_feature_imitation(X, y, cgp, seed=100000+iteration*1000+config['seed']*1000000,
                                        n_gens=config['generations'], n_pop=config['population'])
            atomic_pickle(fit_file, jax.device_get(fit))
        population = fit['repertoire'].genotypes
        eval_file = folder / 'population_evaluation.npz'
        if not eval_file.exists():
            phase('population_evaluation', iteration=iteration)
            seeds = config['selection_seed']+np.arange(config['selection_episodes'])
            returns = student_returns(population, seeds, 'population_selection')
            save_npz(eval_file, returns=returns, reset_seeds=seeds,
                     training_losses=-np.asarray(fit['repertoire'].fitnesses[:, 0]))
        with np.load(eval_file) as data:
            returns = data['returns']
        valid = np.isfinite(returns).all(axis=1)
        if not valid.any():
            raise ValueError('No finite population candidate')
        selected = int(np.argmax(np.where(valid, returns.mean(axis=1), -np.inf)))
        policy = jax.tree.map(lambda x: jnp.asarray(x[selected]), population)
        atomic_pickle(folder / 'individual.pickle', jax.device_get(policy))
        metric_file = folder / 'summary.json'
        if not metric_file.exists():
            phase('student_validation', iteration=iteration)
            vr = student_returns(singleton(policy), validation, 'dagger_validation')[0]
            finite = bool(np.isfinite(vr).all())
            write(metric_file, dict(iteration=iteration, dataset_size=len(X), selected_candidate=selected,
                  selection_reward=float(returns[selected].mean()), validation_mean=float(vr.mean()) if finite else None,
                  validation_returns=vr.tolist() if finite else None, validation_finite=finite,
                  train_mse=float(feature_policy_mse(policy, cgp, jnp.asarray(X), jnp.asarray(y))),
                  heldout_mse=float(feature_policy_mse(policy, cgp, jnp.asarray(test_X), jnp.asarray(test_y))),
                  teacher_target=target, matched=matches(float(vr.mean()), target), policy=str(folder / 'individual.pickle')))
        metric = read(metric_file)
        history.append(metric)
        if metric['validation_finite'] and (best is None or metric['validation_mean'] > best['validation_mean']):
            best = metric
        write(output / 'dagger_progress.json', dict(history=history, best=best, teacher_target=target))
        del fit, population
        if best and best['matched'] or iteration+1 == config['iterations']:
            break
        collection = folder / 'collected_dataset.npz'
        if not collection.exists():
            phase('dagger_collection', iteration=iteration)
            nx, ny = collect(policy, config['collection_seed']+iteration*1000+np.arange(config['collection_episodes']))
            if not len(nx):
                raise RuntimeError('No valid DAgger transitions')
            save_npz(collection, X=nx, y=ny)
        with np.load(collection) as data:
            X, y = np.concatenate([X, data['X']]), np.concatenate([y, data['y']])
        jax.clear_caches()
    if best is None:
        raise RuntimeError('All DAgger validation candidates invalid')
    write(output / 'selected_source.json', best)
    policy = jax.tree.map(jnp.asarray, pickle.loads(Path(best['policy']).read_bytes()))
    dagger_policy = policy
    refined = not best['matched'] and config.get('use_cmaes', True)
    if refined:
        phase('cmaes')
        policy = refine(policy, cgp, X, student_returns, config, output, target, validation)
    phase('final_test')
    final_test_path = output / 'final_evaluation.json'
    if not final_test_path.exists():
        final_validation = student_returns(singleton(policy), validation, 'final_validation')[0]
        final_test = student_returns(singleton(policy), tests, 'final_test')[0]
        dagger_test = (student_returns(singleton(dagger_policy), tests, 'dagger_final_test')[0]
                       if refined else final_test)
        if not all(np.isfinite(r).all() for r in (final_validation, final_test, dagger_test)):
            raise ValueError('Nonfinite final evaluation')
        write(final_test_path, dict(validation_mean=float(final_validation.mean()), test_mean=float(final_test.mean()),
              validation_returns=final_validation.tolist(), test_returns=final_test.tolist(),
              dagger_test_mean=float(dagger_test.mean()), dagger_test_returns=dagger_test.tolist(),
              teacher_test_mean=read(teacher_file)['test_mean'], teacher_validation_mean=target,
              validation_seeds=validation.tolist(), test_seeds=tests.tolist(),
              matched=matches(float(final_validation.mean()), target)))
    atomic_pickle(output / 'individual.pickle', jax.device_get(policy))
    write(output / 'status.json', dict(status='complete', cmaes_run=refined,
          dagger_iterations=len(history), selected_dagger_iteration=best['iteration'],
          final_evaluation=read(final_test_path), selected_policy=str(output / 'individual.pickle'), finished_at=time.time()))


def refine(policy, cgp, observations, student_returns, config, output, target, validation):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from qdax.baselines.cmaes import CMAES
    from distillation.fit_feature_imitation import sanitize_features
    from distillation.policy_refinement.readout_cmaes import optimize
    from distillation.policy_refinement.readout_scaling import calibrate
    weights = np.asarray(policy['weights']['custom_weights'])
    initial = weights.ravel()
    actions = weights.size // (config['features']+1)
    directory = output / 'cmaes'
    directory.mkdir(exist_ok=True)
    transform = directory / 'coordinate_transform.npz'
    if transform.exists():
        with np.load(transform) as data:
            if not np.array_equal(initial, data['initial']):
                raise ValueError('CMA source differs')
            scales = data['scales']
    else:
        features = np.asarray(jax.jit(jax.vmap(lambda obs: sanitize_features(cgp.apply(policy, obs))))(jnp.asarray(observations)))
        design = np.column_stack([features, np.ones(len(features))])
        optimizer = CMAES(population_size=config['cma_population'], search_dim=len(initial),
                          fitness_function=lambda _: jnp.asarray(0.), init_sigma=1., mean_init=jnp.zeros(len(initial)))
        first = np.asarray(optimizer.sample(optimizer.init(), jax.random.fold_in(jax.random.key(config['seed']), 0)))
        directions = np.concatenate([first, np.random.default_rng(74123).standard_normal((64, len(initial)))])
        action_dirs = directions.reshape(-1, config['features']+1, actions).transpose(0, 2, 1).reshape(-1, len(initial))
        matrix = weights.reshape(config['features']+1, actions)
        scales, calibration = calibrate([design]*actions, [matrix[:, i] for i in range(actions)], action_dirs, config['cma_action_rms'])
        scales = scales.reshape(actions, config['features']+1).T.ravel()
        temp = transform.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.savez_compressed(f, initial=initial, scales=scales)
        temp.replace(transform)
        write(directory / 'calibration.json', calibration)
    def decode(vector):
        value = (jnp.asarray(initial)+jnp.asarray(scales)*vector).reshape(weights.shape)
        return dict(policy, weights=dict(policy['weights'], custom_weights=value))
    decode_batch = jax.jit(jax.vmap(decode))
    def evaluate(vectors, seeds):
        return student_returns(decode_batch(jnp.asarray(vectors)), seeds, 'cmaes_evaluation')
    best, summary = optimize(np.zeros_like(initial), evaluate, directory,
                             generations=config['cma_generations'], population=config['cma_population'], sigma=1.,
                             seed=config['seed'], provenance=dict(teacher=config['job'], source=str(output / 'selected_source.json')),
                             target_reward=target, validation_seeds=validation)
    return decode(jnp.asarray(best))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--cpu-list', help='Linux CPU affinity, set before importing JAX')
    args = p.parse_args()
    if args.cpu_list:
        import os
        os.sched_setaffinity(0, {int(cpu) for cpu in args.cpu_list.split(',')})
    try:
        run(read(args.config), args.output)
    except Exception as error:
        write(args.output / 'failure.json', dict(error=repr(error), timestamp=time.time()))
        raise


if __name__ == '__main__':
    main()
