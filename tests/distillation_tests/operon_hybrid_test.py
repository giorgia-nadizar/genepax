import jax
import jax.numpy as jnp
import numpy as np
from distillation.operon.hybrid import hybrid_action, make_hybrid_evaluator, make_hybrid_collector, teacher_matched
from distillation.operon.population import evaluate_population


def constant(value):
    return {k:jnp.asarray(v) for k,v in dict(code=[0],left=[0],right=[0],variable=[0],
                                            value=[value],root=0,scale=1.,offset=0.).items()}


def actor(obs, key):
    return jnp.array([.1,.2,.3]), {}


def test_frozen_current_and_teacher_actions_and_labels():
    action,label=hybrid_action(actor,jnp.zeros(2),jax.random.key(0),{0:constant(-.7)},1,constant(.8))
    np.testing.assert_allclose(action,[-.7,.8,.3])
    np.testing.assert_allclose(label,[.1,.2,.3])
    final,_=hybrid_action(actor,jnp.zeros(2),jax.random.key(0),{0:constant(-.7),1:constant(.8)},2,constant(-.4))
    np.testing.assert_allclose(final,[-.7,.8,-.4])


def test_reward_gate_does_not_accept_unsolved_or_nonfinite():
    assert teacher_matched(3194.,3194.)
    assert not teacher_matched(3193.,3194.)
    assert not teacher_matched(float('nan'),3194.)


def test_batched_hybrid_matches_direct_and_collector_keeps_teacher_labels():
    from brax import envs
    from distillation.rollouts import rollout, masked_return
    env=envs.get_environment('hopper',backend='generalized')
    frozen={0:constant(-.1)}
    programs=jax.tree.map(lambda *a:jnp.stack(a),constant(.2),constant(-.2))
    evaluate=make_hybrid_evaluator(env,actor,frozen,1,8)
    returns=evaluate_population(programs,evaluate,seed=50,episodes=2,batch_size=3)
    for i in range(2):
        program=jax.tree.map(lambda a:a[i],programs)
        for j in range(2):
            def action(obs,key,step):return hybrid_action(actor,obs,key,frozen,1,program)
            _,_,r,d=rollout(env,jax.random.key(50+j),action,8)
            np.testing.assert_allclose(returns[i,j],masked_return(r,d),rtol=1e-5)
    X,y=make_hybrid_collector(env,actor,frozen,1,8)(constant(.2),70,2)
    assert 0<len(X)<=16
    np.testing.assert_allclose(y,np.tile([.1,.2,.3],(len(X),1)),rtol=1e-6)


def test_weighted_bootstrap_keeps_weighting_when_all_replay_fits():
    from distillation.operon.hybrid import sample_fit_indices
    weights=np.array([100000.,1.,1.,1.])
    uniform=sample_fit_indices(weights,4,0,weighted=False)
    weighted=sample_fit_indices(weights,4,0,weighted=True)
    np.testing.assert_array_equal(np.sort(uniform),np.arange(4))
    np.testing.assert_array_equal(weighted,np.zeros(4,dtype=int))
