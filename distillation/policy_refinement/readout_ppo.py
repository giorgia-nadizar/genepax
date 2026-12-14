"""Frozen CGP feature actor for PPO: only normalized linear-readout offsets train."""
import jax
import jax.numpy as jnp
import numpy as np
from brax.training import distribution,networks
from brax.training.agents.ppo.networks import PPONetworks
from flax import linen
from distillation.fit_feature_imitation import make_feature_cgp
from distillation.rollouts import sanitize_action


class ClippedGaussian(distribution.NormalDistribution):
    """PPO likelihood is on the latent Gaussian; only environment actions clip.

    This is not a truncated-Gaussian density. Brax retains raw_action and uses
    that latent sample in the likelihood ratio, so no inverse clipping or
    clipped-action density is needed. Deterministic mode matches the CGP action.
    """
    def postprocess(self,event):return jnp.clip(event,-1.,1.)


class ReadoutActor:
    def __init__(self,bundle,scales,noise_std=.05):
        self.graphs=jax.tree.map(jnp.asarray,bundle['graphs'])
        if len(self.graphs)!=6:raise ValueError('This pilot expects six scalar-action CGPs')
        self.initial=jnp.stack([g['weights']['custom_weights'] for g in self.graphs])
        self.scales=jnp.asarray(scales).reshape(self.initial.shape)
        if self.initial.shape!=(6,17) or noise_std<=0:raise ValueError('Invalid readout shape/noise')
        if not np.isfinite(np.asarray(self.initial)).all() or not np.isfinite(scales).all():raise ValueError('Nonfinite readout')
        self.noise_std=noise_std
        self.cgp=make_feature_cgp(17,1,16,50)

    def init(self,key):return {'offset':jnp.zeros(102)}

    def features(self,observations):
        flat=observations.reshape((-1,17))
        features=jnp.stack([jax.vmap(lambda o:self.cgp.apply(g,o))(flat) for g in self.graphs],axis=1)
        design=jnp.concatenate([features,jnp.ones(features.shape[:-1]+(1,))],axis=-1)
        return jax.lax.stop_gradient(design)

    def apply(self,normalizer,params,observations):
        # Raw observations define the fixed CGP representation; only the critic
        # uses the trainer's running observation normalization.
        weights=self.initial+self.scales*params['offset'].reshape(6,17)
        actions=sanitize_action(jnp.sum(self.features(observations)*weights[None,:,:],axis=-1))
        mean=actions.reshape(observations.shape[:-1]+(6,))
        return mean,jnp.full_like(mean,self.noise_std)

    def export(self,params):
        weights=self.initial+self.scales*params['offset'].reshape(6,17)
        result=[]
        for i,g in enumerate(self.graphs):
            result.append(dict(g,weights=dict(g['weights'],custom_weights=weights[i])))
        return dict(graphs=tuple(result))

    def factory(self,observation_size,action_size,preprocess_observations_fn):
        if action_size!=6:raise ValueError('Expected Walker2d actions')
        value=networks.make_value_network(observation_size,preprocess_observations_fn=preprocess_observations_fn,
                                         hidden_layer_sizes=(128,128),activation=linen.tanh)
        return PPONetworks(policy_network=networks.FeedForwardNetwork(init=self.init,apply=self.apply),
                           value_network=value,parametric_action_distribution=ClippedGaussian(6))
