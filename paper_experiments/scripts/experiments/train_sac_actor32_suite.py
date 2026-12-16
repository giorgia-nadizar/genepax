"""Single-hidden-layer 32-unit SAC actors for eight selected environments."""
import argparse
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
BASE=ROOT/'paper_experiments/artifacts/expert_models/sac_actor32_suite_20261215'
MODULE='paper_experiments.scripts.experiments.train_sac_actor32_suite'
SOURCES={
    'inverted_pendulum': 'inverted_pendulum/final',
    'inverted_double_pendulum': 'inverted_double_pendulum/final',
    'hopper': 'hopper/final',
    'walker2d_v5_friction': 'walker2d_v5_actor32_20261204/final',
    'halfcheetah': 'halfcheetah_sac_seed0_20261002/final',
    'reacher': 'reacher_sac_seed0_20261002/final',
    'swimmer': 'swimmer_target_20261005/gamma9999_seed0/final',
    'pusher': 'small_sac_teachers_20261214/runs/pusher/final',
}
JOBS={name:dict(actor=[32],source=source) for name,source in SOURCES.items()}


def make_environment(name):
    if name == 'walker2d_v5_friction':
        from environments.walker2d import make_walker2d_v5_friction
        return make_walker2d_v5_friction(backend='generalized')
    from brax import envs
    return envs.get_environment(name, backend='generalized')


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2));temp.replace(path)


def protocol(name,smoke=False,*,source=None,seed=None,hidden_layers=None):
    source=Path(source) if source is not None else ROOT/'paper_experiments/configs/compact_sac_cpu'/name
    training=json.loads((source/'training_config.json').read_text())
    model=json.loads((source/'model_config.json').read_text())
    training.update(env_name=name,backend='generalized',deterministic_eval=True,max_devices_per_host=1)
    training.setdefault('action_repeat',1)
    training.setdefault('reward_scaling',1.)
    if seed is not None: training['seed']=int(seed)
    fields=('activation','distribution_type','noise_std_type','init_noise_std',
            'state_dependent_std','policy_network_layer_norm','q_network_layer_norm',
            'normalize_observations')
    network={k:model[k] for k in fields}
    network.update(hidden_layer_sizes=list(hidden_layers or [32]),q_hidden_layer_sizes=[256,256])
    # Old Hopper/IDP metadata says Swish, but the unconfigured factory used ReLU.
    if not model.get('network_factory_configured',False):
        network['activation']='relu'
    if smoke:training.update(num_timesteps=64,num_envs=2,num_eval_envs=2,min_replay_size=8,max_replay_size=128,
        batch_size=4,grad_updates_per_step=1,num_evals=2,episode_length=8)
    return training,network


def evaluate(checkpoint,name,horizon,smoke=False):
    import jax
    import jax.numpy as jnp
    import numpy as np
    from brax import envs
    from distillation.networks.sac_utils import load_sac_actor
    from distillation.rollouts import rollout,masked_return
    actor,_=load_sac_actor(checkpoint)
    env=make_environment(name)
    seeds=np.arange(3_100_000,3_100_004 if smoke else 3_100_100)
    def episode(seed):
        def action(obs,key,step):
            value=actor(obs,key)[0];return value,value
        _,_,rewards,dones=rollout(env,jax.random.key(seed),action,horizon)
        return masked_return(rewards,dones)
    run=jax.jit(jax.vmap(episode))
    returns=np.concatenate([np.asarray(run(jnp.asarray(seeds[i:i+4]))) for i in range(0,len(seeds),4)])
    if not np.isfinite(returns).all():raise RuntimeError('Nonfinite test returns')
    return dict(checkpoint=str(checkpoint),environment=name,episode_length=horizon,episodes=len(seeds),
        reset_seeds=seeds.tolist(),returns=returns.tolist(),mean=float(returns.mean()),std=float(returns.std()),
        evaluation_role='Fresh test episodes; never used for checkpoint selection',deterministic=True)


def worker(name,smoke=False,*,output=None,source=None,seed=None,hidden_layers=None,platform='gpu'):
    import jax
    import numpy as np
    import brax
    from brax import envs
    from distillation.networks.sac_utils import load_sac_actor,load_q_value_estimator
    from distillation_experiments.scripts.experiments.train_brax import sac_train,make_network_factory,save_teacher_checkpoint
    if platform not in ('gpu','cpu') or jax.default_backend()!=platform:
        raise RuntimeError(f'{platform} backend required; got {jax.default_backend()}')
    output=Path(output) if output is not None else BASE/('smoke' if smoke else 'runs')/name
    if (output/'status.json').exists() and json.loads((output/'status.json').read_text()).get('status')=='complete':return
    # Do not silently overwrite an interrupted learner or claim exact resume without replay.
    if output.exists():raise RuntimeError(f'Incomplete output exists: {output}; inspect before restarting')
    output.mkdir(parents=True)
    source=Path(source) if source is not None else ROOT/'paper_experiments/configs/compact_sac_cpu'/name
    training,network=protocol(name,smoke,source=source,seed=seed,hidden_layers=hidden_layers)
    env=make_environment(name)
    model=dict(algorithm='sac',env_name=name,backend='generalized',observation_size=env.observation_size,
        action_size=env.action_size,network_factory_configured=True,**network)
    write(output/'training_config.json',training);write(output/'model_config.json',model)
    if name == 'walker2d_v5_friction':
        from environments.walker2d import V5_FRICTION_XML
        import shutil
        shutil.copyfile(V5_FRICTION_XML,output/'walker2d_v5_friction.xml')
    write(output/'provenance.json',dict(jax_version=jax.__version__,brax_version=brax.__version__,smoke=smoke,
        platform=jax.default_backend(),devices=[str(d) for d in jax.devices()],
        initialization='Random, from scratch; source checkpoints supply configurations only',reward_modified=False,
        source_configuration=str(source),
        source_config_sha256={f:__import__('hashlib').sha256((source/f).read_bytes()).hexdigest() for f in ('model_config.json','training_config.json')},
        rationale='Reuse source training settings and effective activation; actor layers recorded in model_config; preserve normalization and separate 256x256 twin Q critics',
        selection='Best deterministic training evaluation; full budget; best and final tested separately'))
    started=time.time();status=dict(status='running',environment=name,pid=os.getpid(),requested_steps=training['num_timesteps'],started_at=datetime.now(timezone.utc).isoformat())
    write(output/'status.json',status)
    def progress(steps,metrics):
        values={k:float(np.asarray(jax.device_get(v))) for k,v in metrics.items()}
        row=dict(steps=int(steps),elapsed_seconds=time.time()-started,**values)
        with (output/'metrics.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        status.update(steps=int(steps),latest_reward=values['eval/episode_reward'],elapsed_seconds=row['elapsed_seconds'])
        write(output/'status.json',status);print(json.dumps(row),flush=True)
    def checkpoint(steps,metrics,state):
        reward=float(metrics['eval/episode_reward'])
        if not np.isfinite(reward):raise RuntimeError('Nonfinite evaluation reward')
        if reward>status.get('best_observed_reward',float('-inf')):
            path=output/f'checkpoints/step_{steps}'
            save_teacher_checkpoint(path,state,model,training,metrics)
            status.update(best_checkpoint=str(path),best_observed_reward=reward,best_observed_step=int(steps))
            write(output/'best.json',dict(checkpoint=str(path),steps=int(steps),reward=reward))
            write(output/'status.json',status)
    try:
        kwargs={k:v for k,v in training.items() if k not in ('env_name','backend')}
        _,params,metrics,state=sac_train(environment=env,eval_env=make_environment(name),
            **kwargs,normalize_observations=network['normalize_observations'],network_factory=make_network_factory(network),
            progress_fn=progress,training_state_fn=checkpoint)
        final=output/'final';save_teacher_checkpoint(final,state,model,training,metrics)
        actor,_=load_sac_actor(status['best_checkpoint']);critic=load_q_value_estimator(status['best_checkpoint'])
        obs=env.reset(jax.random.key(234)).obs;action,_=actor(obs,jax.random.key(235))
        if not np.isfinite(np.asarray(action)).all() or not np.isfinite(np.asarray(critic(obs[None],action[None]))).all():
            raise RuntimeError('Saved actor/critic reload failed')
        del state,params,actor,critic
        jax.clear_caches()
        status.update(status='evaluating',reload_verified=True,final_checkpoint=str(final));write(output/'status.json',status)
        best_test=evaluate(status['best_checkpoint'],name,training['episode_length'],smoke)
        write(output/'best_test.json',best_test)
        final_test=evaluate(final,name,training['episode_length'],smoke)
        write(output/'final_test.json',final_test)
        status.update(status='complete',best_test_mean=best_test['mean'],best_test_std=best_test['std'],
            final_test_mean=final_test['mean'],final_test_std=final_test['std'],elapsed_seconds=time.time()-started)
        write(output/'status.json',status)
    except Exception as exc:
        status.update(status='failed',error=repr(exc));write(output/'status.json',status);raise


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',action='store_true');p.add_argument('--worker',choices=list(JOBS));p.add_argument('--smoke',action='store_true');a=p.parse_args()
    if a.worker:worker(a.worker,a.smoke);return
    BASE.mkdir(parents=True,exist_ok=True)
    lock=(BASE/'queue.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    write(BASE/'plan.json',dict(jobs=JOBS,protocols={name:dict(zip(['training','network'],protocol(name))) for name in JOBS},order=list(JOBS)))
    if not a.run:return
    env=dict(os.environ,JAX_PLATFORMS='cuda,cpu',XLA_PYTHON_CLIENT_PREALLOCATE='false',OPENBLAS_NUM_THREADS='4',OMP_NUM_THREADS='4')
    try:
        for name in JOBS:
            for smoke in [True,False]:
                phase='smoke' if smoke else 'training'
                output=BASE/('smoke' if smoke else 'runs')/name
                if (output/'status.json').exists() and json.loads((output/'status.json').read_text()).get('status')=='complete':continue
                with (BASE/f'{name}_{phase}.log').open('a') as log:
                    command=[sys.executable,'-u','-m',MODULE,'--worker',name]+(['--smoke'] if smoke else [])
                    child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
                    write(BASE/'status.json',dict(status='running',environment=name,phase=phase,pid=child.pid,supervisor_pid=os.getpid(),order=list(JOBS),completed=[n for n in JOBS if (BASE/'runs'/n/'status.json').exists() and json.loads((BASE/'runs'/n/'status.json').read_text()).get('status')=='complete']))
                    if child.wait():raise RuntimeError(f'{name} {phase} failed; see {log.name}')
        write(BASE/'status.json',dict(status='complete'))
    except Exception as exc:
        write(BASE/'status.json',dict(status='failed',error=repr(exc)));raise


if __name__=='__main__':main()
