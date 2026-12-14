import numpy as np
from distillation.policy_refinement.readout_scaling import calibrate


def test_large_features_get_smaller_perturbations_without_changing_baseline():
    rng=np.random.default_rng(42)
    x=rng.normal(size=500)
    design=np.column_stack([x,500*x,np.ones(500)])
    weights=np.array([.1,0.,.2],dtype=np.float32)
    directions=rng.normal(size=(64,3))
    scales,meta=calibrate([design],[weights],directions,.02)
    assert scales[1]<scales[0]/400
    np.testing.assert_array_equal(weights+scales*np.zeros(3,dtype=np.float32),weights)
    baseline=design@weights
    samples=design@(weights+scales*directions).T
    rms=np.sqrt(np.mean((np.clip(samples,-1,1)-np.clip(baseline[:,None],-1,1))**2))
    assert rms<=.020001
    assert meta['action_rms'][0]<=.02


def test_constant_and_tiny_features_do_not_get_unbounded_scales():
    design=np.column_stack([np.zeros(100),np.ones(100)*1e-12,np.ones(100)])
    scales,meta=calibrate([design],[np.zeros(3)],np.ones((32,3)),.02)
    assert np.isfinite(scales).all()
    assert scales.max()<=.02
