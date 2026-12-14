"""Full surviving Operon population export and batched single-action evaluation.

Operon's individuals_ contains Parents then Offspring; only the first
population_size entries are surviving parents (GeneticAlgorithmBase layout).
"""
import numpy as np
import jax
import jax.numpy as jnp
from distillation.rollouts import sanitize_action

NAMES=['constant','variable','+','-','*','/','aq','sin','cos','tanh','sqrt','square','exp','log']


def pack_tree(tree, variables, width, scale=1., offset=0.):
    nodes=list(tree.Nodes)
    if len(nodes)>width:raise ValueError('Tree exceeds padded width')
    code=np.zeros(width,np.int32);left=code.copy();right=code.copy();variable=code.copy();value=np.zeros(width,np.float32)
    for i,n in enumerate(nodes):
        if n.Name not in NAMES:raise ValueError(f'Unsupported Operon node: {n.Name}')
        code[i]=NAMES.index(n.Name);value[i]=n.Value
        if n.IsVariable:variable[i]=int(variables[n.HashValue][1:])-1
        if n.Arity:
            left[i]=i-1
            if n.Arity==2:right[i]=i-2-int(nodes[i-1].Length)
            elif n.Arity!=1:raise ValueError('Only unary/binary nodes supported')
    return dict(code=code,left=left,right=right,variable=variable,value=value,
                root=np.int32(len(nodes)-1),scale=np.float32(scale),offset=np.float32(offset))


def raw_action(program,obs):
    def step(values,i):
        a=values[program['left'][i]];b=values[program['right'][i]]
        val=program['value'][i];x=obs[program['variable'][i]]
        v=jax.lax.switch(program['code'][i],[
            lambda:val,lambda:val*x,lambda:a+b,lambda:a-b,lambda:a*b,lambda:a/b,
            lambda:a/jnp.sqrt(1+b*b),lambda:jnp.sin(a),lambda:jnp.cos(a),lambda:jnp.tanh(a),
            lambda:jnp.sqrt(a),lambda:a*a,lambda:jnp.exp(a),lambda:jnp.log(a)])
        return values.at[i].set(v),None
    values,_=jax.lax.scan(step,jnp.zeros(program['code'].shape,jnp.float32),jnp.arange(program['code'].shape[0]))
    return values[program['root']]*program['scale']+program['offset']


def native_predict(tree, X):
    # Keep the Fortran backing array alive until the native evaluator finishes.
    import pyoperon as op
    backing=np.asfortranarray(X,dtype=np.float32)
    dataset=op.Dataset(backing)
    return np.asarray(op.Evaluate(op.DispatchTable(),tree,dataset,op.Range(0,len(backing)))).copy()


def export_population(model,fit_X,fit_y):
    """Apply the wrapper's affine calibration to every surviving parent."""
    import pyoperon as op
    parents=model.individuals_[:model.population_size]
    assert len(parents)==model.population_size
    width=max(len(p.Genotype.Nodes) for p in parents)
    records=[];programs=[]
    for i,individual in enumerate(parents):
        tree=individual.Genotype
        pred=native_predict(tree,fit_X)
        # Degenerate constant trees otherwise yield huge cancelling scale/offset
        # coefficients in Operon's float32 fit. Use the exact constant LS solution.
        if np.ptp(pred.astype(np.float64)) <= 1e-7 * max(1.,float(np.max(np.abs(pred)))):
            scale,offset=0.,float(np.mean(fit_y,dtype=np.float64))
        else:
            scale,offset=op.FitLeastSquares(pred,np.asarray(fit_y))
        calibration_valid=bool(np.isfinite(pred).all() and np.isfinite([scale,offset]).all())
        if not calibration_valid:scale,offset=1.,0.
        program=pack_tree(tree,model.variables_,width,scale,offset)
        expression=f'({float(scale):.17g}) * ({op.InfixFormatter.Format(tree,model.variables_,17)}) + ({float(offset):.17g})'
        records.append(dict(candidate=i,expression=expression,length=len(tree.Nodes),scale=float(scale),offset=float(offset),calibration_valid=calibration_valid))
        programs.append(program)
    return jax.tree.map(lambda *xs:jnp.asarray(np.stack(xs)),*programs),records


def prediction_agreement(prediction, native, *, rtol=2e-4, atol=2e-4):
    """Audit numerical portability without relaxing the original tolerance.

    Ill-conditioned trees can amplify backend arithmetic differences. Such
    candidates must be excluded from selection, rather than abort the run.
    """
    prediction, native = np.asarray(prediction), np.asarray(native)
    if prediction.shape != native.shape:
        raise ValueError('Prediction shapes differ')
    finite = bool(np.isfinite(prediction).all() and np.isfinite(native).all())
    error = np.abs(prediction.astype(np.float64) - native.astype(np.float64)) if finite else None
    return dict(numerical_valid=bool(finite and np.allclose(prediction, native, rtol=rtol, atol=atol)),
                numerical_max_abs_error=float(error.max()) if finite else float('inf'))


def make_population_evaluator(environment,steps,episodes):
    def episode(program,key):
        def step(carry,_):
            state,alive,total=carry
            action=sanitize_action(jnp.array([raw_action(program,state.obs)]))
            nxt=environment.step(state,action)
            total=total+jnp.where(alive,nxt.reward,0.)
            return (nxt,alive&(nxt.done==0),total),None
        end,_=jax.lax.scan(step,(environment.reset(key),jnp.array(True),jnp.array(0.)),None,length=steps)
        return end[2]
    return jax.jit(jax.vmap(lambda p,seeds:jax.vmap(lambda seed:episode(p,jax.random.key(seed)))(seeds),in_axes=(0,None)))


def evaluate_population(programs,evaluate,*,seed,episodes,batch_size=32):
    size=len(programs['root']);results=[]
    for start in range(0,size,batch_size):
        indices=np.minimum(np.arange(start,start+batch_size),size-1)
        batch=jax.tree.map(lambda x:x[indices],programs)
        values=np.asarray(evaluate(batch,jnp.arange(seed,seed+episodes)))[:min(batch_size,size-start)]
        results.append(values)
    return np.concatenate(results)
