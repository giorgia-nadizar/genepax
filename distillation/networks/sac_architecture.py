"""SAC factory supporting a smaller actor without shrinking the critic."""
from brax.training.agents.sac import networks as sac_networks


def make_sac_networks(*, q_hidden_layer_sizes=None, **kwargs):
    network = sac_networks.make_sac_networks(**kwargs)
    if q_hidden_layer_sizes is not None:
        critic_kwargs = dict(kwargs, hidden_layer_sizes=tuple(q_hidden_layer_sizes))
        critic = sac_networks.make_sac_networks(**critic_kwargs).q_network
        network = network.replace(q_network=critic)
    return network
