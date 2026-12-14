"""Explicit opt-in Walker2d variant with equal left/right foot friction."""
from pathlib import Path

from brax.envs.walker2d import Walker2d
from brax.io import mjcf

V5_FRICTION_XML = Path(__file__).resolve().parent / 'assets/walker2d_v5_friction.xml'


def make_walker2d_v5_friction(*, backend='generalized', **kwargs):
    """Use the local Brax model with both sliding-friction coefficients at 1.9.

    Walker2d supplies the original observation, reward, termination and reset
    logic. Replace its system before any reset or compilation. This changes
    only foot friction relative to the copied Brax 0.14.2 asset; it does not
    reproduce all Gymnasium Walker2d-v5 physics or behavior.
    """
    environment = Walker2d(backend=backend, **kwargs)
    environment.sys = mjcf.load(V5_FRICTION_XML)
    return environment


# Brax Walker2d actuator order: thigh, knee, ankle, then their left counterparts.
LEG_ACTIONS = {"right": (0, 1, 2), "left": (3, 4, 5)}
