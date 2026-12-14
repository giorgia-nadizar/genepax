import jax
import jax.numpy as jnp
import numpy as np
from brax.envs.base import Env, State
from brax.envs.wrappers.training import EpisodeWrapper, AutoResetWrapper
from environments.walker2d_smooth import ActionChangeWrapper, ResetActionHistory, wrap_for_training


class Toy(Env):
    observation_size = 1
    action_size = 2
    backend = 'test'

    def reset(self, key):
        return State(pipeline_state=None, obs=jnp.zeros(1), reward=jnp.array(0.), done=jnp.array(0.))

    def step(self, state, action):
        assert state.obs.shape == (1,)
        return state.replace(obs=state.obs+1, reward=jnp.array(3.))


def test_standard_reward_and_history():
    env = ActionChangeWrapper(Toy(), .1)
    state = env.reset(jax.random.key(0))
    state = env.step(state, jnp.array([1., -1.]))
    np.testing.assert_allclose(state.reward, 2.8)
    assert float(state.metrics['standard_reward']) == 3
    np.testing.assert_array_equal(state.obs, [1])
    np.testing.assert_array_equal(state.info['previous_action'], [1, -1])
    state = env.step(state, jnp.array([1., -1.]))
    assert float(state.reward) == 3 and float(state.metrics['action_change_cost']) == 0
    zero = ActionChangeWrapper(Toy(), 0.)
    assert float(zero.step(zero.reset(jax.random.key(0)), jnp.ones(2)).reward) == 3


def test_autoreset_clears_action_history():
    env = ResetActionHistory(AutoResetWrapper(EpisodeWrapper(ActionChangeWrapper(Toy(), .1), episode_length=1, action_repeat=1)))
    state = env.reset(jax.random.key(0))
    step = jax.jit(env.step)
    state = step(state, jnp.array([1., -1.]))
    np.testing.assert_array_equal(state.obs, [0])
    np.testing.assert_array_equal(state.info['previous_action'], [0, 0])
    state = step(state, jnp.array([-1., 1.]))
    # Cost relative to zero, not to the preceding episode's opposite action.
    np.testing.assert_allclose(state.metrics['action_change_cost'], .2)


def test_batched_sac_transitions_receive_penalized_reward():
    from brax.training.acting import actor_step
    env = wrap_for_training(ActionChangeWrapper(Toy(), .01), episode_length=2, action_repeat=1)
    # Match SAC's legacy PRNGKey batch shape, expected by EpisodeWrapper.
    state = env.reset(jax.random.split(jax.random.PRNGKey(0), 2))
    actions = jnp.array([[1., -1.], [.5, -.5]])
    def policy(obs, key): return actions, {}
    state, transition = jax.jit(lambda state: actor_step(env, state, policy, jax.random.key(1),
                                                       extra_fields=('truncation',)))(state)
    np.testing.assert_allclose(transition.reward, [2.98, 2.995], atol=1e-6)
    np.testing.assert_allclose(state.metrics['standard_reward'], [3., 3.])
    # Same action on the second step incurs zero change cost, then the time
    # limit resets history. The next episode must incur the initial cost again.
    state, transition = actor_step(env, state, policy, jax.random.key(1), extra_fields=('truncation',))
    np.testing.assert_allclose(transition.reward, [3., 3.])
    np.testing.assert_array_equal(state.info['previous_action'], np.zeros((2, 2)))
    state, transition = actor_step(env, state, policy, jax.random.key(1), extra_fields=('truncation',))
    np.testing.assert_allclose(transition.reward, [2.98, 2.995], atol=1e-6)


def test_actual_walker_reward_differs_only_by_action_change():
    from environments.walker2d_smooth import make_environment
    from environments.walker2d import make_walker2d_v5_friction
    base = make_walker2d_v5_friction()
    penalized = make_environment(.01)
    key = jax.random.key(32)
    initial = (base.reset(key), penalized.reset(key))
    actions = jnp.stack([jnp.full(6, .25), jnp.full(6, -.25), jnp.full(6, -.25)])
    def step(states, action):
        a = base.step(states[0], action)
        b = penalized.step(states[1], action)
        return (a, b), (a.reward, b.reward, b.metrics['action_change_cost'], a.obs, b.obs)
    _, (standard, shaped, cost, obs_a, obs_b) = jax.jit(lambda carry: jax.lax.scan(step, carry, actions))(initial)
    np.testing.assert_allclose(cost, [.00375, .015, 0.], atol=1e-7)
    np.testing.assert_allclose(standard-shaped, cost, atol=1e-6)
    np.testing.assert_allclose(obs_a, obs_b, atol=1e-6)
    assert obs_b.shape == (3, 17)
