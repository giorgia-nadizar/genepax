"""Hybrid control for sequential distillation of arbitrary action subsets.

The current student controls explicitly indexed actions. A fixed-action callback
can apply earlier students; the teacher supplies all remaining actions. Neither
observation size, action count, group size nor policy representation is fixed.
"""
import jax
import jax.numpy as jnp

from distillation.evaluation import finite_prefix_mask
from distillation.rollouts import masked_return, rollout, sanitize_action, valid_transition_mask

def combine_action_subset(teacher_action, student_action, indices):
    """Replace indexed actions, preserving their supplied order and other outputs.

    Indices must be static integers when traced by JAX. They may describe one
    action, a non-contiguous group, or the complete controller.
    """
    indices = tuple(indices)
    if teacher_action.ndim != 1:
        raise ValueError('Expected a flat teacher action vector')
    if not indices or len(set(indices)) != len(indices) or any(i < 0 or i >= teacher_action.shape[0] for i in indices):
        raise ValueError('Expected distinct action indices within the teacher action vector')
    if student_action.shape != (len(indices),):
        raise ValueError('Action shapes do not match the requested subset')
    return teacher_action.at[jnp.asarray(indices)].set(sanitize_action(student_action))


def hybrid_trace(policy, student_action, actor, environment, indices, *, seed, steps, fixed_action=None):
    """Run teacher + earlier frozen students + the current action-group student.

    ``fixed_action(observation, teacher_action)`` returns a full action vector
    with prior students applied. The current student's indices override that
    vector. Returned labels always contain the original full teacher action.
    """
    def action_fn(observation, key, _step):
        teacher_action, _ = actor(observation, key)
        partial = student_action(policy, observation)
        base = teacher_action if fixed_action is None else fixed_action(observation, teacher_action)
        return combine_action_subset(base, partial, indices), teacher_action
    return rollout(environment, jax.random.key(seed), action_fn, steps)


def evaluate_action_hybrid(policy, student_action, actor, environment, indices, *, seed, steps, episodes, fixed_action=None):
    def episode(s):
        _, _, rewards, dones = hybrid_trace(policy, student_action, actor, environment, indices,
                                            seed=s, steps=steps, fixed_action=fixed_action)
        return masked_return(rewards, dones)
    return jax.vmap(episode)(seed + jnp.arange(episodes))


def collect_action_hybrid(policy, student_action, actor, environment, indices, *, seed, steps, episodes, fixed_action=None):
    """Collect full observations and full teacher labels under hybrid control.

    Full labels let a critic evaluate the complete action vector.
    Fitting selects the current student's target columns using its indices.
    """
    def episode(s):
        X, y, rewards, dones = hybrid_trace(policy, student_action, actor, environment, indices,
                                           seed=s, steps=steps, fixed_action=fixed_action)
        valid = valid_transition_mask(dones).astype(bool)
        finite = finite_prefix_mask(X, y)
        return X, y, valid & finite, masked_return(rewards, dones), jnp.sum(valid & ~finite)
    X, y, masks, rewards, invalid = jax.vmap(episode)(seed + jnp.arange(episodes))
    X = jnp.concatenate([X[i][masks[i]] for i in range(episodes)])
    y = jnp.concatenate([y[i][masks[i]] for i in range(episodes)])
    if len(X) == 0:
        raise RuntimeError('Hybrid controller collected no finite transitions')
    return X, y, dict(behavior_reward=float(jnp.mean(rewards)), new_samples=len(X),
                      invalid_transitions=int(jnp.sum(invalid)), collection_trajectories=episodes)
