import jax
import jax.numpy as jnp
import numpy as np
import pyoperon as op
from pyoperon.sklearn import SymbolicRegressor
from distillation.operon.population import native_predict,export_population, raw_action, pack_tree, make_population_evaluator, evaluate_population


def test_native_population_predictions_and_parent_count():
    X=np.random.default_rng(4).normal(size=(50,3)).astype(np.float32)
    y=X[:,0]-2*X[:,1]
    model=SymbolicRegressor(population_size=30,pool_size=30,generations=3,max_length=15,
        initialization_max_length=10,objectives=['mse','length'],allowed_symbols='add,sub,mul,aq,tanh,constant,variable',
        n_threads=1,random_state=3).fit(X,y)
    programs,rows=export_population(model,X,y)
    assert len(rows)==30 and len(model.individuals_)==60
    pred=np.asarray(jax.jit(jax.vmap(lambda p:jax.vmap(lambda x:raw_action(p,x))(X)))(programs))
    for i,r in enumerate(rows):
        native=native_predict(model.individuals_[i].Genotype,X)*r['scale']+r['offset']
        np.testing.assert_allclose(pred[i],native,rtol=1e-4,atol=1e-4)


def test_batched_environment_matches_direct_rollout_and_padding():
    from brax import envs
    from distillation.rollouts import rollout,masked_return
    environment=envs.get_environment('inverted_double_pendulum',backend='generalized')
    programs=[]
    for value in [0.,.2,-.2]:
        tree=op.Tree([op.Node.Constant(value)]).UpdateNodes()
        programs.append(pack_tree(tree,{},1))
    population=jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*programs)
    evaluator=make_population_evaluator(environment,25,2)
    batched=evaluate_population(population,evaluator,seed=12,episodes=2,batch_size=2)
    assert batched.shape==(3,2)
    for i,value in enumerate([0.,.2,-.2]):
        def action(obs,key,step):return jnp.array([value]),jnp.array([value])
        direct=[]
        for seed in [12,13]:
            _,_,rewards,dones=rollout(environment,jax.random.key(seed),action,25)
            direct.append(float(masked_return(rewards,dones)))
        np.testing.assert_allclose(batched[i],direct,rtol=2e-5,atol=2e-4)


def test_native_prediction_keeps_noncontiguous_input_alive():
    X=np.random.default_rng(5).normal(size=(70,8)).astype(np.float32)[::2]
    backing=np.asfortranarray(X)
    ds=op.Dataset(backing)
    variable=sorted(ds.Variables,key=lambda v:v.Index)[-1]
    node=op.Node.Variable(1);node.HashValue=variable.Hash;node.Value=-.68
    tree=op.Tree([node,op.Node.Tanh()]).UpdateNodes()
    np.testing.assert_allclose(native_predict(tree,X),np.tanh(-.68*X[:,-1]),rtol=1e-5,atol=1e-6)
