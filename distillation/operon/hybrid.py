"""Sequential Operon policies: frozen expressions, one candidate, ANN remainder."""
import jax
import jax.numpy as jnp
import numpy as np

from distillation.operon.population import raw_action
from distillation.rollouts import rollout, sanitize_action, valid_transition_mask
from distillation.evaluation import finite_prefix_mask


def hybrid_action(actor, observation, key, frozen, action_index=None, program=None):
    """Return the hybrid action and the unchanged full ANN supervision label."""
    teacher, _ = actor(observation, key)
    action = teacher
    for index, previous in frozen.items():
        action = action.at[index].set(raw_action(previous, observation))
    if action_index is not None:
        if action_index in frozen:
            raise ValueError('Current action must not already be frozen')
        action = action.at[action_index].set(raw_action(program, observation))
    return sanitize_action(action), teacher


def make_hybrid_evaluator(environment, actor, frozen, action_index, steps):
    """Batched candidate × episode evaluation of the entire hybrid controller."""
    def episode(program, seed):
        key = jax.random.key(seed)
        def step(carry, _):
            state, key, alive, total = carry
            key, action_key = jax.random.split(key)
            action, _ = hybrid_action(actor, state.obs, action_key, frozen, action_index, program)
            nxt = environment.step(state, action)
            total += jnp.where(alive, nxt.reward, 0.)
            return (nxt, key, alive & (nxt.done == 0), total), None
        result, _ = jax.lax.scan(step, (environment.reset(key), key, jnp.array(True), jnp.array(0.)),
                                 None, length=steps)
        return result[3]
    return jax.jit(jax.vmap(lambda program, seeds: jax.vmap(lambda seed: episode(program, seed))(seeds),
                            in_axes=(0, None)))


def make_hybrid_collector(environment, actor, frozen, action_index, steps):
    def episode(program, seed):
        def action(observation, key, _step):
            return hybrid_action(actor, observation, key, frozen, action_index, program)
        X, y, rewards, dones = rollout(environment, jax.random.key(seed), action, steps)
        valid = valid_transition_mask(dones).astype(bool) & finite_prefix_mask(X, y)
        return X, y, valid
    batched = jax.jit(jax.vmap(episode, in_axes=(None, 0)))
    def collect(program, seed, episodes):
        X, y, valid = batched(program, jnp.arange(seed, seed + episodes))
        # Boolean indexing stays outside JIT; labels include all ANN actions for later stages.
        X, y = X[valid], y[valid]
        if len(X) == 0:
            raise RuntimeError('No valid transitions from hybrid collection')
        return X, y
    return collect


def teacher_matched(reward, teacher_reward):
    """Strict gate: budget exhaustion never counts as teacher matching."""
    return bool(np.isfinite(reward) and np.isfinite(teacher_reward) and reward >= teacher_reward)


def sample_fit_indices(weights, fit_samples, seed, *, weighted):
    """Use replacement for Q weights so weighting survives even when fit size == replay size."""
    probabilities = np.asarray(weights, dtype=float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or probabilities.sum() <= 0:
        raise ValueError('Sampling weights must be finite, nonnegative, with positive sum')
    probabilities = probabilities / probabilities.sum()
    count = min(fit_samples, len(probabilities))
    return np.random.default_rng(seed).choice(len(probabilities), count, replace=weighted,
        p=probabilities if weighted else None)
