import numpy as np
import pytest
from research.run_validation_study import generate_dgp

def test_validation_dgp_is_reproducible_and_shapes_match():
    for scenario in ("null","linear","nonlinear"):
        a=generate_dgp(scenario,123,n=120); b=generate_dgp(scenario,123,n=120)
        assert all(x.shape==(120,) for x in a)
        assert all(np.array_equal(x,y) for x,y in zip(a,b))

def test_validation_dgp_rejects_unknown_scenario():
    with pytest.raises(ValueError): generate_dgp("unknown",1,n=100)
