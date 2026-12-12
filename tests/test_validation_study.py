import numpy as np
import pytest
from research.run_validation_study import generate_dgp, wilson, NULLS, ALTS

def test_generators_reproducible_finite():
    for s in (*NULLS,*ALTS):
        a=generate_dgp(s,123,120); b=generate_dgp(s,123,120)
        assert all(v.shape==(120,) and np.isfinite(v).all() for v in a)
        assert all(np.array_equal(v,w) for v,w in zip(a,b))

def test_effect_changes_alternative_not_null():
    assert not np.array_equal(generate_dgp("linear",1,120,.2)[0],generate_dgp("linear",1,120,.8)[0])
    assert np.array_equal(generate_dgp("null_common_driver",1,120,.2)[0],generate_dgp("null_common_driver",1,120,.8)[0])

def test_wilson_and_unknown_scenario():
    lo,hi=wilson(5,100); assert lo<.05<hi
    with pytest.raises(ValueError): generate_dgp("unknown",1,100)
