import json
from pathlib import Path
import jax.numpy as jnp
import numpy as np
import pytest
from distillation.policy_refinement.readout_ars import ars_step,optimize_readout,configuration


def test_ars_formula_ranks_directions_and_normalizes_rewards():
    theta=np.zeros(2,dtype=np.float32);directions=np.eye(2,dtype=np.float32)
    result,sigma,used=ars_step(theta,directions,np.array([3.,10.]),np.array([1.,2.]),top_directions=1,step_size=.1)
    assert sigma==4 and used==1
    np.testing.assert_allclose(result,[0.,.2])
    same,_,_=ars_step(theta,directions,np.ones(2),np.ones(2),top_directions=2,step_size=.1)
    np.testing.assert_array_equal(same,theta)


def test_nonfinite_directions_are_not_selected():
    result,_,used=ars_step(np.zeros(2),np.eye(2),[np.nan,3.],[1.,1.],top_directions=2,step_size=.1)
    assert used==1;np.testing.assert_allclose(result,[0.,.2])


def fixture():
    policy=dict(genes={'outputs':jnp.array([2]),'functions':jnp.array([0,1])},
                weights={'custom_weights':jnp.zeros(3),'program_inputs':jnp.array([.1,1.]),'inputs1':jnp.ones(2)})
    opts=dict(iterations=5,directions=4,top_directions=2,step_size=.1,noise=.05,episodes=2,batch_size=4)
    return policy,opts


def evaluator(pop,seeds):
    np.testing.assert_array_equal(np.asarray(pop['genes']['outputs']),np.full((len(pop['genes']['outputs']),1),2))
    np.testing.assert_array_equal(np.asarray(pop['weights']['inputs1']),np.ones((len(pop['genes']['outputs']),2)))
    theta=np.asarray(pop['weights']['custom_weights'])
    return np.repeat((-np.square(theta-.5).sum(axis=1))[:,None],len(seeds),axis=1)


def test_refines_only_readout_retains_best_and_resumes_exactly(tmp_path):
    policy,opts=fixture()
    result,returns,meta=optimize_readout(policy,evaluator,options=opts,seed=2,validation_seeds=np.array([9,10]),directory=tmp_path/'full')
    assert meta['post_refinement_reward']>meta['pre_refinement_reward']
    assert meta['refinement_fresh_after']>meta['refinement_fresh_before']
    np.testing.assert_array_equal(result['genes']['functions'],policy['genes']['functions'])
    np.testing.assert_array_equal(result['weights']['program_inputs'],policy['weights']['program_inputs'])
    calls=0
    def interrupted(pop,seeds):
        nonlocal calls
        calls+=1
        if calls==5:raise RuntimeError('simulated interruption after committed round')
        return evaluator(pop,seeds)
    with pytest.raises(RuntimeError):
        optimize_readout(policy,interrupted,options=opts,seed=2,validation_seeds=np.array([9,10]),directory=tmp_path/'resumed')
    resumed,r2,m2=optimize_readout(policy,evaluator,options=opts,seed=2,validation_seeds=np.array([9,10]),directory=tmp_path/'resumed')
    np.testing.assert_array_equal(resumed['weights']['custom_weights'],result['weights']['custom_weights'])
    np.testing.assert_array_equal(r2,returns)
    with np.load(tmp_path/'full/round_00000.npz') as data:
        assert data['perturbation_returns'].shape==(8,2)
        assert not set(data['training_seeds'])&{9,10,10000009,10000010}
    with pytest.raises(ValueError,match='source/config changed'):
        optimize_readout(policy,evaluator,options=opts|{'noise':.2},seed=2,validation_seeds=np.array([9,10]),directory=tmp_path/'full')


def test_paper_defaults_and_disabled_path():
    assert configuration({'env':'walker2d_v5_friction'}) is None
    opts=configuration({'env':'walker2d_v5_friction','readout_refinement':{'method':'ars'}})
    assert (opts['iterations'],opts['directions'],opts['top_directions'],opts['episodes'])==(3000,64,16,4)
    assert opts['step_size']==.01 and opts['noise']==.015


def test_unchanged_readout_reuses_baseline_test_estimate(tmp_path):
    policy,opts=fixture()
    calls=[]
    def constant_reward(pop,seeds):
        calls.append(len(seeds))
        return np.ones((len(pop['weights']['custom_weights']),len(seeds)))
    _,_,meta=optimize_readout(policy,constant_reward,options=opts,seed=0,
                            validation_seeds=np.array([9,10]),directory=tmp_path)
    assert not meta['refinement_readout_changed']
    assert meta['refinement_fresh_before']==meta['refinement_fresh_after']
    assert len(calls)==2+2*opts['iterations']
