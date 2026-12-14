"""Warm-start reward refinement in readout space, with resumable CMA-ES."""
import json
from pathlib import Path
import pickle
import time
import jax
import jax.numpy as jnp
import numpy as np
from qdax.baselines.cmaes import CMAES
from distillation.policy_refinement.readout_ars import atomic_pickle, ars_step


def optimize(initial, evaluate, directory, *, generations=200, population=32, sigma=.05, seed=0, provenance=None, method='cmaes', ars_step_size=.1, target_reward=None, validation_seeds=None):
    """evaluate(vectors, reset_seeds) returns candidate × episode rewards.

    Search episodes rotate each generation; the sample winner and distribution
    mean compete on fixed validation episodes. The baseline is always eligible.
    Disjoint test episodes never affect optimization or checkpoint choice.
    """
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    initial=np.asarray(initial,dtype=np.float32)
    if initial.ndim!=1 or not np.isfinite(initial).all():raise ValueError('Invalid initial vector')
    if generations<1 or population<4 or sigma<=0:raise ValueError('Invalid CMA-ES budget')
    if method not in ('cmaes','ars'):raise ValueError('Unknown optimizer')
    if method=='ars' and (population%2 or ars_step_size<=0):raise ValueError('Invalid ARS settings')
    config=dict(generations=generations,population=population,sigma=sigma,seed=seed,
                initial=initial.tolist(),provenance=provenance,
                training_seed_base=6100000,validation_seeds=list(range(6200000,6200010)),test_seeds=list(range(6300000,6300010)))
    if target_reward is not None:
        if not np.isfinite(target_reward):raise ValueError('Invalid target reward')
        config['target_reward']=float(target_reward)
    if validation_seeds is not None:config['validation_seeds']=list(map(int,validation_seeds))
    if method=='ars':config.update(method=method,ars_step_size=ars_step_size,top_directions=population//4)
    cp=directory/'config.json'
    if cp.exists() and json.loads(cp.read_text())!=config:raise ValueError('Run configuration changed')
    cp.write_text(json.dumps(config,indent=2))
    optimizer=CMAES(population_size=population,search_dim=len(initial),num_best=population//2,
                    fitness_function=lambda _:jnp.asarray(0.),init_sigma=sigma,mean_init=jnp.asarray(initial))
    sample=jax.jit(optimizer.sample);update=jax.jit(optimizer.update_state)
    validation=np.array(config['validation_seeds']);test=np.array(config['test_seeds'])
    def score(vectors,seeds):
        returns=np.asarray(evaluate(np.asarray(vectors),seeds))
        if returns.shape!=(len(vectors),len(seeds)):raise ValueError('Invalid reward shape')
        return returns
    checkpoint=directory/'state.pickle'
    if checkpoint.exists():
        state=pickle.loads(checkpoint.read_bytes());state['optimizer']=jax.tree.map(jnp.asarray,state['optimizer'])
    else:
        baseline=score(initial[None],validation)[0]
        if not np.isfinite(baseline).all():raise ValueError('Invalid baseline')
        fresh=score(initial[None],test)[0]
        state=dict(generation=0,optimizer=optimizer.init(),best=initial.copy(),best_returns=baseline,
                   baseline_returns=baseline,baseline_test_returns=fresh,history=[])
        atomic_pickle(checkpoint,jax.device_get(state))
    for generation in range(state['generation'],generations):
        if target_reward is not None and state['best_returns'].mean()>=target_reward:break
        started=time.perf_counter()
        key=jax.random.fold_in(jax.random.key(seed),generation)
        if method=='ars':
            directions=np.asarray(jax.random.normal(key,(population//2,len(initial))))
            center=np.asarray(state['optimizer'].mean)
            vectors=np.concatenate([center+sigma*directions,center-sigma*directions])
        else:
            vectors=np.asarray(sample(state['optimizer'],key))
        seeds=6100000+generation*4+np.arange(4)
        returns=score(vectors,seeds)
        valid=np.isfinite(returns).all(axis=1)&np.isfinite(vectors).all(axis=1)
        means=np.where(valid,returns.mean(axis=1),-np.inf)
        order=np.argsort(-means,kind='stable')
        if method=='ars':
            proposed,_,_=ars_step(center,directions,means[:population//2],means[population//2:],
                                  top_directions=population//4,step_size=ars_step_size)
            state['optimizer']=state['optimizer'].replace(mean=jnp.asarray(proposed))
        elif valid.sum()>=population//2:
            proposed=update(state['optimizer'],jnp.asarray(vectors[order[:population//2]]))
            if not all(np.isfinite(np.asarray(v)).all() for v in jax.tree.leaves(proposed)):
                raise RuntimeError('Nonfinite CMA-ES state')
            state['optimizer']=proposed
        shortlist=np.stack([vectors[order[0]] if valid.any() else state['best'],np.asarray(state['optimizer'].mean)])
        validation_returns=score(shortlist,validation)
        scores=np.where(np.isfinite(validation_returns).all(axis=1),validation_returns.mean(axis=1),-np.inf)
        winner=int(np.argmax(scores))
        if scores[winner]>state['best_returns'].mean():
            state.update(best=shortlist[winner].copy(),best_returns=validation_returns[winner].copy())
        row=dict(generation=generation+1,search_best=float(means[order[0]]) if valid.any() else None,
                 sample_validation=float(scores[0]) if np.isfinite(scores[0]) else None,
                 mean_validation=float(scores[1]) if np.isfinite(scores[1]) else None,
                 best_validation=float(state['best_returns'].mean()),sigma=float(state['optimizer'].sigma),
                 seconds=time.perf_counter()-started)
        np.savez_compressed(directory/f'generation_{generation:04d}.npz',parameters=vectors,training_seeds=seeds,
                            training_returns=returns,validation_parameters=shortlist,validation_returns=validation_returns)
        state['history'].append(row);state['generation']=generation+1
        atomic_pickle(checkpoint,jax.device_get(state))
        temp=directory/'progress.tmp';temp.write_text(json.dumps(dict(status='running',baseline=float(state['baseline_returns'].mean()),history=state['history']),indent=2));temp.replace(directory/'progress.json')
        print(f"{method.upper()} {generation+1}/{generations}: validation best={row['best_validation']:.2f}, sample={row['sample_validation']}, center={row['mean_validation']}, sigma={row['sigma']:.5f}",flush=True)
    fresh_path=directory/'test_returns.npy'
    if np.array_equal(state['best'],initial):fresh=state['baseline_test_returns']
    elif fresh_path.exists():fresh=np.load(fresh_path)
    else:fresh=score(state['best'][None],test)[0]
    np.save(fresh_path,fresh)
    summary=dict(status='complete',generations=generations,baseline_validation=float(state['baseline_returns'].mean()),
                 best_validation=float(state['best_returns'].mean()),baseline_test=float(state['baseline_test_returns'].mean()),
                 refined_test=float(fresh.mean()),baseline_test_returns=state['baseline_test_returns'].tolist(),refined_test_returns=fresh.tolist())
    if target_reward is not None:
        summary.update(generations=state['generation'],generation_budget=generations,target_reward=target_reward,
                       target_met=bool(state['best_returns'].mean()>=target_reward))
    (directory/'summary.json').write_text(json.dumps(summary,indent=2))
    return state['best'],summary
