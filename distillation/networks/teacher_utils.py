"""Teacher inference dispatch for saved SAC directories and PPO checkpoints."""
import json
from pathlib import Path


def load_teacher_actor(checkpoint_path):
    path=Path(checkpoint_path)
    if path.is_file() and path.suffix=='.pkl':
        model=json.loads((path.parent.parent/'model_config.json').read_text())
        if model.get('algorithm')!='ppo' or model.get('env_name') not in ('ant','humanoid','pusher'):
            raise ValueError('Unsupported PPO teacher format')
        from importlib import import_module
        loader=import_module(f"distillation_experiments.scripts.experiments.train_{model['env_name']}_teacher")
        return loader.load_actor(path),model
    from distillation.networks.sac_utils import load_sac_actor
    return load_sac_actor(path)


def load_teacher_critic(checkpoint_path):
    path=Path(checkpoint_path)
    if path.is_file():
        raise ValueError('PPO checkpoints do not contain an action-value critic; supply an auxiliary critic explicitly')
    from distillation.networks.sac_utils import load_q_value_estimator
    return load_q_value_estimator(path)
