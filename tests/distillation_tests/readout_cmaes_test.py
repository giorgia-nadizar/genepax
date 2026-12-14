import json
import numpy as np
import pytest
from distillation.policy_refinement.readout_cmaes import optimize


@pytest.mark.parametrize('method',['cmaes','ars'])
def test_warm_start_improvement_and_exact_resume(tmp_path,method):
    initial=np.zeros(4,dtype=np.float32)
    def evaluate(vectors,seeds):
        return np.repeat(-np.square(vectors-.4).sum(axis=1)[:,None],len(seeds),axis=1)
    kwargs=dict(generations=12,population=8,sigma=.15,method=method)
    best,summary=optimize(initial,evaluate,tmp_path/'full',**kwargs)
    assert summary['best_validation']>summary['baseline_validation']
    calls=0
    def interrupted(vectors,seeds):
        nonlocal calls
        calls+=1
        if calls==7:raise RuntimeError('interrupted')
        return evaluate(vectors,seeds)
    with pytest.raises(RuntimeError):optimize(initial,interrupted,tmp_path/'resume',**kwargs)
    resumed,_=optimize(initial,evaluate,tmp_path/'resume',**kwargs)
    np.testing.assert_array_equal(best,resumed)
    with pytest.raises(ValueError,match='configuration changed'):
        optimize(initial,evaluate,tmp_path/'full',**(kwargs|dict(sigma=.1)))
    with np.load(tmp_path/'full/generation_0000.npz') as data:
        assert data['parameters'].shape==(8,4)
        assert data['training_returns'].shape==(8,4)
        assert not set(data['training_seeds'])&set(range(6200000,6200010))


def test_baseline_retained_for_flat_reward(tmp_path):
    initial=np.array([2.,-3.],dtype=np.float32)
    def evaluate(vectors,seeds):return np.ones((len(vectors),len(seeds)))
    best,summary=optimize(initial,evaluate,tmp_path,generations=2,population=4)
    np.testing.assert_array_equal(best,initial)
    assert summary['baseline_test']==summary['refined_test']==1


def test_target_stops_and_resumes_without_search(tmp_path):
    calls=[]
    def evaluate(vectors,seeds):
        calls.append(tuple(seeds))
        return np.full((len(vectors),len(seeds)),3.)
    kwargs=dict(generations=20,population=4,target_reward=2.,validation_seeds=range(90000,90010))
    best,summary=optimize(np.zeros(4),evaluate,tmp_path,**kwargs)
    assert summary['target_met'] and summary['generations']==0
    assert calls[0]==tuple(range(90000,90010))
    assert len(calls)==2
    optimize(np.zeros(4),evaluate,tmp_path,**kwargs)
    assert len(calls)==2


def test_target_stops_after_improvement(tmp_path):
    def evaluate(vectors,seeds):
        return np.repeat((np.linalg.norm(vectors,axis=1)>0)[:,None],len(seeds),axis=1).astype(float)
    _,summary=optimize(np.zeros(4),evaluate,tmp_path,generations=20,population=4,target_reward=.5)
    assert summary['target_met'] and summary['generations']==1
