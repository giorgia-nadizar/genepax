"""Walker2d action-change objective with an unchanged standard-reward metric."""
import jax.numpy as jnp
from brax.envs.base import Wrapper
from environments.walker2d import make_walker2d_v5_friction


class ActionChangeWrapper(Wrapper):
    def __init__(self, env, coefficient):
        super().__init__(env)
        if coefficient < 0:
            raise ValueError('Nonnegative coefficient required')
        self.coefficient = coefficient
        self.base_observation_size = env.observation_size

    @property
    def observation_size(self):
        return self.base_observation_size

    def reset(self, key):
        state = self.env.reset(key)
        metrics = dict(state.metrics, standard_reward=jnp.array(0.), action_delta_sq=jnp.array(0.),
                       action_change_cost=jnp.array(0.))
        return state.replace(info=dict(state.info, previous_action=jnp.zeros(self.action_size)), metrics=metrics)

    def step(self, state, action):
        # Reward bookkeeping only: previous actions are not policy inputs.
        previous = state.info['previous_action']
        following = self.env.step(state, action)
        delta_sq = jnp.sum(jnp.square(action - previous))
        standard = following.reward
        cost = self.coefficient * delta_sq
        metrics = dict(following.metrics, standard_reward=standard, action_delta_sq=delta_sq,
                       action_change_cost=cost)
        return following.replace(info=dict(following.info, previous_action=action),
                                 reward=standard - cost, metrics=metrics)


class ResetActionHistory(Wrapper):
    """Wrap outside AutoReset so both physical and time-limit resets clear history."""
    def step(self, state, action):
        following = self.env.step(state, action)
        previous = following.info['previous_action']
        previous = jnp.where(following.done[..., None], jnp.zeros_like(previous), previous)
        return following.replace(info=dict(following.info, previous_action=previous))


def wrap_for_training(env, **kwargs):
    from brax.envs.wrappers import training
    return ResetActionHistory(training.wrap(env, **kwargs))


def make_environment(coefficient, backend='generalized'):
    return ActionChangeWrapper(make_walker2d_v5_friction(backend=backend), coefficient)
