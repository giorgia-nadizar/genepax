from pathlib import Path
import xml.etree.ElementTree as ET

import brax
import jax
import jax.numpy as jnp
import numpy as np

from environments.walker2d import V5_FRICTION_XML, make_walker2d_v5_friction


def test_local_xml_changes_only_right_foot_friction():
    original=ET.parse(Path(brax.__file__).parent/'envs/assets/walker2d.xml').getroot()
    modified=ET.parse(V5_FRICTION_XML).getroot()
    right=modified.find(".//geom[@name='foot_geom']")
    left=modified.find(".//geom[@name='foot_left_geom']")
    assert right.attrib['friction']==left.attrib['friction']=='1.9 0.1 0.1'
    assert modified.attrib['model']=='walker2d_v5_friction'
    modified.set('model', original.attrib['model'])
    right.set('friction','0.9 0.1 0.1')
    assert ET.tostring(original)==ET.tostring(modified)


def test_symmetric_environment_resets_and_steps():
    env=make_walker2d_v5_friction()
    np.testing.assert_allclose(np.asarray(env.sys.geom_friction)[[4,7],0],[1.9,1.9])
    state=jax.jit(env.reset)(jax.random.key(0))
    following=jax.jit(env.step)(state,jnp.zeros(6))
    assert state.obs.shape==following.obs.shape==(17,)
    assert env.action_size==6 and env.backend=='generalized'
    assert np.isclose(float(env.dt),.008)
    assert np.isfinite(np.asarray(following.obs)).all()
    assert np.isfinite(float(following.reward))
