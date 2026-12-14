from pathlib import Path
import numpy as np
import pytest
from distillation.operon.population import prediction_agreement


def test_reproduced_cancellation_candidate_is_rejected_without_aborting():
    data=np.load(Path(__file__).parent/'fixtures/operon_cancellation_219.npz')
    audit=prediction_agreement(data['gpu'],data['native'])
    assert not audit['numerical_valid']
    assert 0.0058<audit['numerical_max_abs_error']<0.006
    # The next, well-conditioned candidate remains eligible.
    assert prediction_agreement(np.array([.5,-.4]),np.array([.5,-.4]))['numerical_valid']


def test_original_tolerance_and_nonfinite_guard_are_preserved():
    assert prediction_agreement([.0001],[0.])['numerical_valid']
    assert not prediction_agreement([.0003],[0.])['numerical_valid']
    assert not prediction_agreement([np.nan],[np.nan])['numerical_valid']
    assert not prediction_agreement([np.inf],[np.inf])['numerical_valid']
    with pytest.raises(ValueError):prediction_agreement([1.,2.],[1.])
