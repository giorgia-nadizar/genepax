"""Environment-independent action groups, routing order and teacher labels."""
from typing import NamedTuple
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from distillation.action_hybrid import combine_action_subset, evaluate_action_hybrid, collect_action_hybrid


class State(NamedTuple):
    obs: object
    reward: object
    done: object


class Environment:
    def reset(self,key):
        return State(jnp.arange(5,dtype=float),jnp.asarray(0.),jnp.asarray(False))

    def step(self,state,action):
        # Distinguish every action's contribution and expose post-terminal errors.
        reward=jnp.where(state.done,jnp.nan,jnp.dot(action,jnp.arange(1,8)))
        return State(state.obs,reward,jnp.asarray(True))


@pytest.mark.parametrize('indices',[(3,),(4,1),tuple(range(7))])
def test_arbitrary_groups_preserve_frozen_actions_and_original_teacher_labels(indices):
    labels=jnp.arange(7,dtype=float)/10
    def actor(obs,key):return labels,{}
    outputs=jnp.linspace(-2.,2.,len(indices))
    def student(policy,obs):
        assert obs.shape==(5,)
        return outputs
    def frozen(obs,teacher):
        return combine_action_subset(teacher,jnp.array([-.8,-.9]),(0,6))
    expected=np.asarray(labels).copy();expected[[0,6]]=[-.8,-.9]
    expected[list(indices)]=np.clip(np.asarray(outputs),-1,1)
    expected_reward=expected@np.arange(1,8)
    returns=jax.jit(lambda:evaluate_action_hybrid(None,student,actor,Environment(),indices,
        seed=3,steps=3,episodes=2,fixed_action=frozen))()
    np.testing.assert_allclose(returns,expected_reward,atol=1e-6)
    X,y,info=collect_action_hybrid(None,student,actor,Environment(),indices,
        seed=3,steps=3,episodes=2,fixed_action=frozen)
    assert X.shape==(2,5) and y.shape==(2,7)
    np.testing.assert_array_equal(y,np.tile(labels,(2,1)))
    assert info['new_samples']==2 and info['invalid_transitions']==0


@pytest.mark.parametrize('indices',[(),(1,1),(-1,),(7,)])
def test_invalid_groups_rejected(indices):
    with pytest.raises(ValueError):
        combine_action_subset(jnp.zeros(7),jnp.zeros(len(indices)),indices)
