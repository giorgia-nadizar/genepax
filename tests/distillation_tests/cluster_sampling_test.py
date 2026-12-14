import numpy as np
import pytest
from distillation.cluster_sampling import CentroidSampler,resample_and_label,PAPER_PRESETS
from distillation_experiments.scripts.experiments.collect_orcaid_dataset import split_source


def test_uniform_centroids_not_occupancy_and_fresh_labels(tmp_path):
    X=np.r_[np.zeros((990,2)),np.ones((10,2))*10]
    calls=[]
    def teacher(x):calls.append(len(x));return (x[:,0]**2+3*x[:,1])[:,None]
    samples,labels,sampler,ids=resample_and_label(X,teacher,n_clusters=2,n_samples=10000,sigma=.1,seed=5,label_batch_size=333)
    assert 4500<np.bincount(ids)[0]<5500
    assert sorted(sampler.counts)==[10,990]
    assert sum(calls)==10000 and max(calls)<=333
    np.testing.assert_allclose(labels[:,0],samples[:,0]**2+3*samples[:,1])
    center_raw=sampler.centroids[ids]*sampler.span+sampler.minimum
    np.testing.assert_allclose((samples-center_raw).std(axis=0),[1.,1.],rtol=.04)
    assert samples.min()<0 and samples.max()>10  # Unclipped default.
    sampler.save(tmp_path/'sampler.npz');loaded=CentroidSampler.load(tmp_path/'sampler.npz')
    X2,ids2=loaded.sample(10000,sigma=.1,seed=5)
    np.testing.assert_array_equal(samples,X2);np.testing.assert_array_equal(ids,ids2)


def test_constant_binary_and_onehot_patterns_preserved():
    X=np.array([[0,7,0,1],[1,7,1,0],[2,7,0,1],[3,7,1,0]],float)
    s=CentroidSampler.fit(X,n_clusters=1,binary_indices=(2,3))
    Y,_=s.sample(500,sigma=2.,seed=3,clip=True)
    assert np.all(Y[:,1]==7) and np.isin(Y[:,2:],[0,1]).all()
    assert np.all(Y[:,2:].sum(axis=1)==1) and Y[:,0].min()>=0 and Y[:,0].max()<=3


def test_heldout_not_used_for_scaling_and_seed_reproducibility():
    X=np.arange(200,dtype=float).reshape(100,2)
    train,test,ti,vi=split_source(X,source_steps=70,test_samples=20,seed=4)
    assert not set(ti)&set(vi)
    changed=X.copy();changed[vi]=1e9
    new_train,_,_,_=split_source(changed,source_steps=70,test_samples=20,seed=4)
    a=CentroidSampler.fit(train,n_clusters=3,seed=7);b=CentroidSampler.fit(new_train,n_clusters=3,seed=7)
    np.testing.assert_array_equal(a.centroids,b.centroids)
    np.testing.assert_array_equal(a.minimum,b.minimum)


def test_elbow_and_explicit_parameters():
    rng=np.random.default_rng(0)
    X=np.r_[rng.normal(-10,.1,(100,2)),rng.normal(10,.1,(100,2))]
    s=CentroidSampler.fit(X,elbow_k=[1,2,3,4],seed=0)
    assert s.metadata['selected_k']==2
    assert PAPER_PRESETS['halfcheetah']==dict(source_steps=100000,n_clusters=6000,n_samples=40000,sigma=.01)
    assert 'walker2d' not in PAPER_PRESETS
    with pytest.raises(ValueError):CentroidSampler.fit([[0],[1]],n_clusters=3)
    with pytest.raises(ValueError):CentroidSampler.fit([[0],[np.nan]],n_clusters=1)
    with pytest.raises(ValueError):CentroidSampler.fit([[0],[.5]],n_clusters=1,binary_indices=(0,))
    with pytest.raises(ValueError):resample_and_label([[0],[1]],lambda x:np.full((len(x),1),np.nan),n_clusters=1,n_samples=4,sigma=.1)


def test_dataset_cli_relabels_and_saves_split(tmp_path,monkeypatch):
    import sys,json
    import jax.numpy as jnp
    from distillation.networks import sac_utils
    from distillation_experiments.scripts.experiments import collect_orcaid_dataset as cli
    checkpoint=tmp_path/'teacher';source=tmp_path/'source.npz';out=tmp_path/'out'
    observations=np.arange(600,dtype=np.float32).reshape(200,3)/100
    np.savez(source,X=observations,y=np.zeros((200,1)),metadata_json=json.dumps(dict(teacher_checkpoint=str(checkpoint))))
    def actor(X,key):return jnp.square(X[:,:1]),{}
    monkeypatch.setattr(sac_utils,'load_sac_actor',lambda p:(actor,dict(env_name='halfcheetah',observation_size=3)))
    monkeypatch.setattr(sys,'argv',['collect','--teacher',str(checkpoint),'--source-dataset',str(source),
        '--output',str(out),'--preset','halfcheetah','--source-steps','100','--test-samples','20',
        '--clusters','4','--samples','80','--sigma','.01','--label-batch-size','13'])
    cli.main()
    with np.load(out/'initial_dataset.npz') as data:
        assert data['X'].shape==(80,3) and data['test_X'].shape==(20,3)
        np.testing.assert_allclose(data['y'],np.square(data['X'][:,:1]),rtol=1e-6)
        np.testing.assert_allclose(data['test_y'],np.square(data['test_X'][:,:1]),rtol=1e-6)
        assert not set(data['source_train_indices'])&set(data['source_test_indices'])
        metadata=json.loads(str(data['metadata_json']))
        assert metadata['source_rows']==100 and metadata['n_clusters']==4
    assert (out/'sampler.npz').exists()
