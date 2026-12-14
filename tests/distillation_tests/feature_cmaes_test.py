"""Small CPU simulations only; no Brax training experiments."""
import pickle
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from policy_search.feature_cmaes import (
    evaluate_readout_policy, make_readout_optimizer, search_feature_cmaes,
)
from distillation.fit_feature_imitation import feature_policy_action, make_feature_cgp


class State(NamedTuple):
    obs: object
    reward: object
    done: object


class QuadraticEnvironment:
    observation_size = 1
    action_size = 2

    def reset(self, key):
        return State(jax.random.uniform(key, (1,), minval=-1, maxval=1),
                     jnp.asarray(0.), jnp.asarray(False))

    def step(self, state, action):
        target = jnp.array([.4 * state.obs[0] + .2, -.3 * state.obs[0] - .1])
        reward = -jnp.sum((action - target) ** 2)
        # Poison post-terminal rewards: they must never enter fitness.
        reward = jnp.where(state.done, jnp.nan, reward)
        return State(state.obs, reward, jnp.asarray(True))


def fixture_policy():
    cgp = make_feature_cgp(1, 2, k=1, n_nodes=2)
    genotype = cgp.init(jax.random.key(0))
    genotype['genes']['outputs'] = jnp.array([0])
    return cgp, genotype


def test_cma_learns_readout_and_intercepts_without_changing_graph():
    cgp, genotype = fixture_policy()
    environment = QuadraticEnvironment()
    optimize = make_readout_optimizer(cgp, environment, n_rounds=35,
                                      population_size=12, episodes=8, steps=3)
    optimized, reward, history = optimize(genotype, jax.random.key(17))
    assert float(reward) > -.002
    assert float(history[-1]) > float(history[0])
    assert np.all(np.diff(history) >= 0)
    for before, after in zip(jax.tree.leaves(genotype['genes']), jax.tree.leaves(optimized['genes'])):
        np.testing.assert_array_equal(before, after)
    for name in genotype['weights']:
        if name != 'custom_weights':
            np.testing.assert_array_equal(genotype['weights'][name], optimized['weights'][name])
    np.testing.assert_allclose(optimized['weights']['custom_weights'].reshape(2, 2),
                               [[.4, -.3], [.2, -.1]], atol=.06)
    restored = pickle.loads(pickle.dumps(optimized))
    keys = jax.random.split(jax.random.key(0), 8)
    actual = evaluate_readout_policy(restored, cgp, environment, keys, steps=3)
    np.testing.assert_allclose(actual.mean(), reward, atol=1e-7)
    np.testing.assert_allclose(feature_policy_action(restored, cgp, jnp.array([.5])),
                               [.4, -.25], atol=.06)


def test_repeatable_and_fresh_start_ignores_inherited_coefficients():
    cgp, genotype = fixture_policy()
    optimize = make_readout_optimizer(cgp, QuadraticEnvironment(), n_rounds=3,
                                      population_size=4, episodes=2, steps=1)
    first = optimize(genotype, jax.random.key(4))
    inherited = cgp.update_weights(genotype, {'custom_weights': jnp.full(4, 100.)})
    second = optimize(inherited, jax.random.key(4))
    for a, b in zip(jax.tree.leaves(first), jax.tree.leaves(second)):
        np.testing.assert_array_equal(a, b)


def test_exact_round_budget_maximization_and_best_sample_retention(monkeypatch):
    import policy_search.feature_cmaes as module

    class ScheduledCMA:
        def __init__(self, **kwargs):
            pass

        def init(self):
            return jnp.asarray(0)

        def sample(self, state, key):
            # The optimum appears only in round 1; round 2 is deliberately worse.
            good = jnp.array([[.4, -.3, .2, -.1], [0., 0., 0., 0.],
                              [0., 0., .8, .8], [0., 0., -.8, -.8]])
            return jnp.where(state == 0, good, jnp.ones((4, 4)))

        def update_state(self, state, ranked):
            # An incorrect ascending ranking poisons the next round.
            correct = jnp.all(ranked[0] == jnp.array([.4, -.3, .2, -.1]))
            return state + jnp.where((state != 0) | correct, 1, 100)

    monkeypatch.setattr(module, 'CMAES', ScheduledCMA)
    cgp, genotype = fixture_policy()
    calls = []
    original = module.evaluate_readout_policy

    def counted(*args, **kwargs):
        result = original(*args, **kwargs)
        jax.debug.callback(lambda x: calls.append(np.asarray(x)), result, ordered=True)
        return result

    monkeypatch.setattr(module, 'evaluate_readout_policy', counted)
    optimize = make_readout_optimizer(cgp, QuadraticEnvironment(), n_rounds=2,
                                      population_size=4, episodes=3, steps=2)
    policy, reward, history = optimize(genotype, jax.random.key(1))
    jax.block_until_ready((policy, reward, history))
    jax.effects_barrier()
    assert len(calls) == 2 * 4
    assert all(x.shape == (3,) for x in calls)
    np.testing.assert_allclose(reward, 0., atol=1e-10)
    np.testing.assert_allclose(history, [0., 0.], atol=1e-10)
    np.testing.assert_allclose(policy['weights']['custom_weights'], [.4, -.3, .2, -.1])


def test_outer_search_stores_reward_matched_readouts_and_elites():
    cgp, _ = fixture_policy()
    environment = QuadraticEnvironment()
    result = search_feature_cmaes(cgp, environment, seed=8, n_gens=2, n_pop=3,
                                 n_rounds=2, cma_population_size=4, episodes=2, steps=2)
    assert result['config']['episode_evaluations'] == 2 * 3 * 2 * 4 * 2
    assert result['history'][1]['best_reward'] >= result['history'][0]['best_reward']
    population = pickle.loads(pickle.dumps(result['repertoire']))
    keys = jax.random.split(jax.random.key(0), 2)
    for i in range(3):
        policy = jax.tree.map(lambda x: x[i], population.genotypes)
        actual = evaluate_readout_policy(policy, cgp, environment, keys, steps=2).mean()
        np.testing.assert_allclose(actual, population.fitnesses[i, 0], atol=1e-7)
    np.testing.assert_allclose(
        evaluate_readout_policy(result['genotype'], cgp, environment, keys, steps=2).mean(),
        result['reward'], atol=1e-7,
    )


def test_all_invalid_rewards_fail_outer_search():
    class InvalidEnvironment(QuadraticEnvironment):
        def step(self, state, action):
            return State(state.obs, jnp.asarray(jnp.nan), jnp.asarray(True))

    cgp, genotype = fixture_policy()
    optimize = make_readout_optimizer(cgp, InvalidEnvironment(), n_rounds=2,
                                      population_size=4, episodes=1, steps=1)
    policy, reward, history = optimize(genotype, jax.random.key(0))
    assert np.isneginf(reward)
    assert np.isneginf(history).all()
    assert np.isfinite(policy['weights']['custom_weights']).all()
    with pytest.raises(FloatingPointError, match='finite rollout reward'):
        search_feature_cmaes(cgp, InvalidEnvironment(), n_gens=1, n_pop=2,
                             n_rounds=1, cma_population_size=4, episodes=1, steps=1)


@pytest.mark.parametrize('kwargs', [
    {'n_rounds': 0}, {'n_rounds': 1.5}, {'steps': 0}, {'episodes': 0},
    {'population_size': 3}, {'sigma': 0}, {'sigma': float('nan')},
])
def test_invalid_inner_configuration(kwargs):
    cgp, _ = fixture_policy()
    with pytest.raises(ValueError):
        make_readout_optimizer(cgp, QuadraticEnvironment(), **kwargs)


def test_invalid_graph_and_outer_configuration():
    with pytest.raises(ValueError, match='dimensions'):
        make_readout_optimizer(make_feature_cgp(2, 1), QuadraticEnvironment())
    cgp, _ = fixture_policy()
    for kwargs in [{'n_gens': 0}, {'n_pop': 1}, {'graph_batch_size': 0}]:
        with pytest.raises(ValueError):
            search_feature_cmaes(cgp, QuadraticEnvironment(), **kwargs)


def test_batched_graph_search_matches_single_graph_batches():
    cgp, _ = fixture_policy()
    kwargs = dict(seed=8, n_gens=2, n_pop=3, n_rounds=2,
                  cma_population_size=4, episodes=2, steps=3)
    single = search_feature_cmaes(cgp, QuadraticEnvironment(), graph_batch_size=1, **kwargs)
    saved = []
    batched = search_feature_cmaes(cgp, QuadraticEnvironment(), graph_batch_size=2,
                                 generation_callback=lambda r, h: saved.append(len(h)), **kwargs)
    assert saved == [1, 2]
    for a, b in zip(jax.tree.leaves(single['repertoire']),
                    jax.tree.leaves(batched['repertoire'])):
        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)


def test_early_termination_matches_masked_rollout_for_mixed_episode_lengths():
    from distillation.rollouts import masked_return, rollout

    class MixedEnvironment(QuadraticEnvironment):
        def reset(self, key):
            return State(jax.random.randint(key, (1,), 1, 5).astype(float),
                         jnp.asarray(0.), jnp.asarray(False))

        def step(self, state, action):
            return State(state.obs - 1, jnp.where(state.done, jnp.nan, action.sum()),
                         (state.obs[0] <= 1) | state.done)

    cgp, genotype = fixture_policy()
    env = MixedEnvironment()
    keys = jax.random.split(jax.random.key(9), 12)

    def reference(key, steps):
        def action_fn(obs, _key, _step):
            action = feature_policy_action(genotype, cgp, obs)
            return action, action
        _, _, rewards, dones = rollout(env, key, action_fn, steps)
        return masked_return(rewards, dones)

    for horizon in (2, 8):
        expected = jax.vmap(lambda key: reference(key, horizon))(keys)
        actual = jax.jit(lambda: evaluate_readout_policy(genotype, cgp, env, keys,
                                                        steps=horizon))()
        np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)


def test_invalid_coefficients_cannot_win_via_action_sanitization(monkeypatch):
    from qdax.baselines.cmaes import CMAES

    class ZeroEnvironment(QuadraticEnvironment):
        def reset(self, key):
            return State(jnp.zeros(1), jnp.asarray(0.), jnp.asarray(False))

        def step(self, state, action):
            return State(state.obs, -jnp.sum(action ** 2), jnp.asarray(True))

    samples = jnp.array([[jnp.nan, jnp.nan, jnp.nan, jnp.nan],
                         [jnp.inf, jnp.inf, jnp.inf, jnp.inf],
                         [0., 0., .5, .5], [0., 0., .8, .8]])
    monkeypatch.setattr(CMAES, 'sample', lambda self, state, key: samples)
    cgp, genotype = fixture_policy()
    optimize = make_readout_optimizer(cgp, ZeroEnvironment(), n_rounds=2,
                                      population_size=4, episodes=1, steps=1)
    policy, reward, _ = optimize(genotype, jax.random.key(0))
    np.testing.assert_allclose(reward, -.5)
    np.testing.assert_allclose(policy['weights']['custom_weights'], [0., 0., .5, .5])


def test_fixed_horizon_masks_post_terminal_nan_rewards():
    cgp, genotype = fixture_policy()
    env = QuadraticEnvironment()
    keys = jax.random.split(jax.random.key(42), 4)
    early = evaluate_readout_policy(genotype, cgp, env, keys, steps=5)
    fixed = jax.jit(lambda: evaluate_readout_policy(
        genotype, cgp, env, keys, steps=5, fixed_horizon=True))()
    assert np.isfinite(fixed).all()
    np.testing.assert_allclose(fixed, early)


def test_outer_allocates_exact_total_rounds(monkeypatch):
    import policy_search.feature_cmaes as module
    calls=[]
    original=module.evaluate_readout_policy
    def counted(*args,**kwargs):
        result=original(*args,**kwargs)
        jax.debug.callback(lambda x:calls.append(np.asarray(x)),result,ordered=True)
        return result
    monkeypatch.setattr(module,'evaluate_readout_policy',counted)
    cgp,_=fixture_policy()
    result=search_feature_cmaes(cgp,QuadraticEnvironment(),n_gens=2,n_pop=3,n_rounds=3,
        total_cma_rounds=13,cma_population_size=4,episodes=2,steps=1,graph_batch_size=3)
    assert result['config']['episode_evaluations']==13*4*2
    assert result['history'][0]['search_timesteps']==7*4*2
    assert result['history'][-1]['search_timesteps']==13*4*2

    jax.effects_barrier()
    assert len(calls)==13*4


def test_warm_cma_retains_exact_optimal_initial_readout():
    cgp,genotype=fixture_policy()
    initial=jnp.array([.4,-.3,.2,-.1])
    optimize=make_readout_optimizer(cgp,QuadraticEnvironment(),n_rounds=3,population_size=4,episodes=3,steps=2,fixed_horizon=True)
    policy,reward,history=optimize(genotype,jax.random.key(5),initial,jnp.full(4,.01))
    np.testing.assert_allclose(reward,0.,atol=1e-10)
    np.testing.assert_array_equal(policy['weights']['custom_weights'],initial)
    assert np.isfinite(history).all()
