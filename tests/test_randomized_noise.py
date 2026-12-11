"""Seeded training noise of the randomized target encoders."""

import importlib.util

import numpy as np
import pandas as pd
import pytest
from category_encoders import (
    CatBoostEncoder,
    GLMMEncoder,
    JamesSteinEncoder,
    LeaveOneOutEncoder,
    MEstimateEncoder,
    WOEEncoder,
)

HAS_STATSMODELS = importlib.util.find_spec('statsmodels') is not None

X = pd.DataFrame({'a': list('pqpqpqpq'), 'b': list('xxyyxxyy')})
y = pd.Series([1, 0, 1, 1, 0, 0, 1, 0])

ENCODERS = [
    (MEstimateEncoder, {'randomized': True}),
    (WOEEncoder, {'randomized': True}),
    (JamesSteinEncoder, {'randomized': True}),
    pytest.param(
        GLMMEncoder,
        {'randomized': True, 'binomial_target': True},
        marks=pytest.mark.skipif(not HAS_STATSMODELS, reason='GLMMEncoder requires statsmodels'),
    ),
    (LeaveOneOutEncoder, {}),
    (CatBoostEncoder, {}),
]


@pytest.mark.parametrize('encoder_class, params', ENCODERS)
def test_seeded_noise_differs_between_columns(encoder_class, params):
    """Each encoded column gets its own noise draw, not a copy of the first one."""
    plain = encoder_class(**params, sigma=0.0).fit_transform(X, y)
    noisy = encoder_class(**params, sigma=0.1, random_state=42).fit_transform(X, y)
    factors = noisy / plain

    assert not np.allclose(factors['a'], factors['b'])


@pytest.mark.parametrize('encoder_class, params', ENCODERS)
def test_seeded_noise_is_reproducible(encoder_class, params):
    """The same seed still gives the same training encoding on every call."""
    encoder = encoder_class(**params, sigma=0.1, random_state=42).fit(X, y)

    pd.testing.assert_frame_equal(encoder.transform(X, y), encoder.transform(X, y))
