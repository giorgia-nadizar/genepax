"""Reward-only ARS refinement of a selected CGP's fixed-graph linear readout.

STRIDES §2.4 / Table 8 supplies task hyperparameters. Only custom_weights are
optimized here, not graph constants or structure. ARS uses antithetic directions,
top-direction ranking, and reward-standard-deviation normalization.
"""
import hashlib
import json
from pathlib import Path
import pickle
import time

import jax
import jax.numpy as jnp
import numpy as np
from distillation.rollouts import rollout, masked_return, sanitize_action

PAPER = {
    'walker2d': dict(iterations=3000, directions=64, top_directions=16, step_size=.01, noise=.015, episodes=4),
    'hopper': dict(iterations=2000, directions=64, top_directions=16, step_size=.005, noise=.0075, episodes=4),
}


def ars_step(theta, directions, plus, minus, *, top_directions, step_size):
    """One ARS update; returns stay on the original environment reward scale."""
    theta=np.asarray(theta);directions=np.asarray(directions)
    plus=np.asarray(plus);minus=np.asarray(minus)
    valid=np.isfinite(plus)&np.isfinite(minus)&np.isfinite(directions).all(axis=1)
    ids=np.flatnonzero(valid)
    ids=ids[np.argsort(-np.maximum(plus[ids],minus[ids]),kind='stable')[:top_directions]]
    if not len(ids):return theta.copy(),0.,0
    sigma=float(np.std(np.concatenate([plus[ids],minus[ids]])))
    if sigma<=1e-12:return theta.copy(),sigma,len(ids)
    update=np.sum((plus[ids]-minus[ids])[:,None]*directions[ids],axis=0)
    proposed=theta+step_size/(len(ids)*sigma)*update
    if not np.isfinite(proposed).all():return theta.copy(),sigma,len(ids)
    return proposed.astype(theta.dtype),sigma,len(ids)


def configuration(config):
    requested=config.get('readout_refinement')
    if not requested or requested.get('method','none')=='none':return None
    if requested.get('method')!='ars':raise ValueError('Only ARS readout refinement is implemented')
    env=config['env']
    task='walker2d' if env.startswith('walker2d') else env
    if task not in PAPER:raise ValueError('No paper ARS defaults for this environment')
    opts=dict(PAPER[task],batch_size=10)
    opts.update({k:v for k,v in requested.items() if k!='method'})
    if set(opts)!=set(PAPER[task])|{'batch_size'}:raise ValueError('Unknown ARS setting')
    for key in ['iterations','directions','top_directions','episodes','batch_size']:
        if not isinstance(opts[key],int) or opts[key]<1:raise ValueError(f'Invalid ARS {key}')
    if opts['top_directions']>opts['directions']:raise ValueError('top_directions exceeds directions')
    if not all(np.isfinite(opts[k]) and opts[k]>0 for k in ['step_size','noise']):raise ValueError('Invalid ARS step/noise')
    return opts


def atomic_pickle(path,value):
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as f:pickle.dump(value,f)
    temp.replace(path)


def fingerprint(policy):
    h=hashlib.sha256()
    for path,leaf in jax.tree_util.tree_flatten_with_path(policy)[0]:
        a=np.asarray(leaf);h.update(str(path).encode());h.update(str((a.shape,a.dtype.str)).encode());h.update(a.tobytes())
    return h.hexdigest()


def optimize_readout(policy,evaluate,*,options,seed,validation_seeds,directory,source_metadata=None):
    """Optimize custom_weights only. evaluate(population, seeds) returns N×E.

    Fixed validation seeds choose best center, including baseline. Fresh training
    seeds per round are shared by every +/- direction. A fixed disjoint test set
    is reported before/after, never used for optimization or checkpoint choice.
    Atomic round checkpoints permit deterministic continuation after interruption.
    """
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    shape=policy['weights']['custom_weights'].shape
    initial=np.asarray(policy['weights']['custom_weights'],dtype=np.float32).reshape(-1)
    if not np.isfinite(initial).all():raise ValueError('Nonfinite starting readout')
    validation_seeds=np.asarray(validation_seeds,dtype=np.int32)
    training_base=100000000+int(seed)*100000
    test_seeds=validation_seeds+10000000
    if training_base < 0 or training_base + options['iterations']*options['episodes'] >= np.iinfo(np.int32).max:
        raise ValueError('ARS seed range exceeds supported int32 reset seeds')
    contract=dict(options=options,seed=int(seed),validation_seeds=validation_seeds.tolist(),
                  policy_sha256=fingerprint(policy),source_metadata=source_metadata)
    cp=directory/'contract.json'
    if cp.exists() and json.loads(cp.read_text())!=contract:raise ValueError('Refinement source/config changed; use a new directory')
    cp.write_text(json.dumps(contract,indent=2))
    def population(vectors):
        n=len(vectors)
        result=jax.tree.map(lambda x:jnp.broadcast_to(x,(n,)+x.shape),policy)
        result['weights']=dict(result['weights'],custom_weights=jnp.asarray(vectors).reshape((n,)+shape))
        return result
    def score(vectors,seeds):
        values=np.asarray(evaluate(population(vectors),jnp.asarray(seeds)))
        if values.shape!=(len(vectors),len(seeds)):raise ValueError('Evaluator must return population × episodes')
        return values
    checkpoint=directory/'state.pickle'
    if checkpoint.exists():
        with checkpoint.open('rb') as f:state=pickle.load(f)
    else:
        baseline=score(initial[None],validation_seeds)[0]
        if not np.isfinite(baseline).all():raise ValueError('Baseline has nonfinite validation return')
        fresh=score(initial[None],test_seeds)[0]
        state=dict(iteration=0,theta=initial,best_theta=initial,best_returns=baseline,
                   baseline_returns=baseline,baseline_test_returns=fresh,history=[],rng=np.random.default_rng(seed).bit_generator.state)
        atomic_pickle(checkpoint,state)
    rng=np.random.default_rng();rng.bit_generator.state=state['rng']
    for iteration in range(state['iteration'],options['iterations']):
        started=time.perf_counter()
        directions=rng.standard_normal((options['directions'],len(initial))).astype(np.float32)
        params=state['theta']
        vectors=np.concatenate([params+options['noise']*directions,params-options['noise']*directions])
        seeds=training_base+iteration*options['episodes']+np.arange(options['episodes'],dtype=np.int32)
        if np.intersect1d(seeds,validation_seeds).size or np.intersect1d(seeds,test_seeds).size:
            raise ValueError('Training and evaluation seed sets overlap')
        rewards=score(vectors,seeds)
        means=rewards.mean(axis=1);n=options['directions']
        proposed,sigma,used=ars_step(params,directions,means[:n],means[n:],
            top_directions=options['top_directions'],step_size=options['step_size'])
        returns=score(proposed[None],validation_seeds)[0]
        valid=np.isfinite(returns).all()
        accepted=bool(valid and returns.mean()>state['best_returns'].mean())
        if accepted:state.update(best_theta=proposed.copy(),best_returns=returns.copy())
        row=dict(iteration=iteration,center_validation_mean=float(returns.mean()) if valid else None,
                 best_validation_mean=float(state['best_returns'].mean()),reward_std=sigma,
                 directions_used=used,improved=accepted,seconds=time.perf_counter()-started)
        np.savez_compressed(directory/f'round_{iteration:05d}.npz',directions=directions,
                            theta_before=params,training_seeds=seeds,perturbation_returns=rewards,
                            theta_after=proposed,validation_returns=returns)
        state.update(theta=proposed,iteration=iteration+1,rng=rng.bit_generator.state)
        state['history'].append(row);atomic_pickle(checkpoint,state)
        (directory/'progress.json').write_text(json.dumps(row,indent=2))
        print(f"  ARS {iteration+1}/{options['iterations']}: center={row['center_validation_mean']} best={row['best_validation_mean']:.2f}",flush=True)
    final_test_path=directory/'fresh_test.npy'
    unchanged=np.array_equal(state['best_theta'],initial)
    if unchanged:
        # GPU physics can vary between identical replays. An unchanged policy
        # has the same held-out estimate, not a spurious tuning effect.
        fresh=state['baseline_test_returns'];np.save(final_test_path,fresh)
    elif final_test_path.exists():fresh=np.load(final_test_path)
    else:
        fresh=score(state['best_theta'][None],test_seeds)[0];np.save(final_test_path,fresh)
    result=jax.tree.map(jnp.asarray,policy)
    result['weights']=dict(result['weights'],custom_weights=jnp.asarray(state['best_theta']).reshape(shape))
    atomic_pickle(directory/'individual.pickle',jax.device_get(result))
    meta=dict(readout_refinement='ars',pre_refinement_reward=float(state['baseline_returns'].mean()),
              post_refinement_reward=float(state['best_returns'].mean()),
              refinement_fresh_before=float(state['baseline_test_returns'].mean()),
              refinement_fresh_after=float(fresh.mean()),refinement_iterations=options['iterations'],
              refinement_episodes=options['iterations']*(2*options['directions']*options['episodes']+len(validation_seeds))+(2 if unchanged else 3)*len(validation_seeds),
              refinement_readout_changed=not unchanged,
              refinement_round_seconds=sum(row['seconds'] for row in state['history']),
              parameter_count=len(initial))
    (directory/'summary.json').write_text(json.dumps(meta,indent=2))
    return result,np.asarray(state['best_returns']),meta


def refine_selected_readout(policy,baseline_returns,config,environment,action_fn,*,directory,seed,evaluation_seed):
    opts=configuration(config)
    if opts is None:return policy,np.asarray(baseline_returns),{}
    steps=config.get('rollout_steps',1000)
    def one(policy,seeds):
        def episode(s):
            def action(obs,key,step):
                a=sanitize_action(action_fn(policy,obs,key));return a,a
            _,_,rewards,dones=rollout(environment,jax.random.key(s),action,steps)
            return masked_return(rewards,dones)
        return jax.vmap(episode)(seeds)
    batch_fn=jax.jit(jax.vmap(one,in_axes=(0,None)))
    def evaluate(pop,seeds):
        n=len(jax.tree.leaves(pop)[0]);chunks=[]
        for start in range(0,n,opts['batch_size']):
            count=min(opts['batch_size'],n-start)
            ids=jnp.minimum(start+jnp.arange(opts['batch_size']),n-1)
            chunks.append(np.asarray(batch_fn(jax.tree.map(lambda x:x[ids],pop),seeds))[:count])
        return np.concatenate(chunks)
    parent=Path(directory)
    directory=parent/'readout_ars'
    if (parent/'individual.pickle').exists() and not (directory/'contract.json').exists():
        raise ValueError('Refinement cannot be enabled retroactively in an existing run; use a new output directory')
    directory.mkdir(exist_ok=True)
    if not (directory/'before.pickle').exists():atomic_pickle(directory/'before.pickle',jax.device_get(policy))
    result,returns,meta = optimize_readout(policy,evaluate,options=opts,seed=seed,
        validation_seeds=evaluation_seed+np.arange(len(baseline_returns)),directory=directory,
        source_metadata=dict(original_population_selection_returns=np.asarray(baseline_returns).tolist()))
    meta["pre_refinement_population_reward"]=float(np.mean(baseline_returns))
    return result,returns,meta
