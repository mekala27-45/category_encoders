"""Golden-value tests for the in-tree contrast matrix construction.

These values were captured from ``patsy.contrasts`` so the in-tree
implementation can be diffed against the previous patsy behaviour
without keeping patsy installed.
"""

import category_encoders as ce
import numpy as np
import pandas as pd
import pytest
from category_encoders._contrasts import ContrastMatrix, Diff, Helmert, Poly, Sum


def _check(actual: ContrastMatrix, expected_matrix, expected_suffixes):
    np.testing.assert_allclose(actual.matrix, expected_matrix, atol=1e-12)
    assert actual.column_suffixes == expected_suffixes


def test_sum_n4():
    _check(
        Sum().code_without_intercept(range(4)),
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, -1, -1]],
        ['[S.0]', '[S.1]', '[S.2]'],
    )


def test_helmert_n4():
    _check(
        Helmert().code_without_intercept(range(4)),
        [[-1, -1, -1], [1, -1, -1], [0, 2, -1], [0, 0, 3]],
        ['[H.1]', '[H.2]', '[H.3]'],
    )


def test_diff_n4():
    _check(
        Diff().code_without_intercept(range(4)),
        [
            [-0.75, -0.5, -0.25],
            [0.25, -0.5, -0.25],
            [0.25, 0.5, -0.25],
            [0.25, 0.5, 0.75],
        ],
        ['[D.0]', '[D.1]', '[D.2]'],
    )


def test_poly_n4():
    sqrt5 = np.sqrt(5)
    _check(
        Poly().code_without_intercept(range(4)),
        [
            [-1.5 / sqrt5, 0.5, -0.5 / sqrt5],
            [-0.5 / sqrt5, -0.5, 1.5 / sqrt5],
            [0.5 / sqrt5, -0.5, -1.5 / sqrt5],
            [1.5 / sqrt5, 0.5, 0.5 / sqrt5],
        ],
        ['.Linear', '.Quadratic', '.Cubic'],
    )


def test_poly_columns_are_orthonormal():
    q = Poly().code_without_intercept(range(7)).matrix
    np.testing.assert_allclose(q.T @ q, np.eye(6), atol=1e-12)


def test_all_contrasts_have_zero_column_means():
    for cls in (Sum, Helmert, Diff, Poly):
        m = cls().code_without_intercept(range(5)).matrix
        np.testing.assert_allclose(m.mean(axis=0), np.zeros(m.shape[1]), atol=1e-12)


def test_n_equals_one_returns_empty_matrix():
    for cls in (Sum, Helmert, Diff, Poly):
        cm = cls().code_without_intercept([0])
        assert cm.matrix.shape == (1, 0)
        assert cm.column_suffixes == []


def test_poly_high_degree_suffixes_use_caret():
    suffixes = Poly().code_without_intercept(range(6)).column_suffixes
    assert suffixes == ['.Linear', '.Quadratic', '.Cubic', '^4', '^5']


@pytest.mark.parametrize(
    'encoder_cls',
    [
        ce.SumEncoder,
        ce.HelmertEncoder,
        ce.BackwardDifferenceEncoder,
        ce.PolynomialEncoder,
    ],
)
@pytest.mark.parametrize('handle_missing', ['error', 'return_nan'])
def test_contrast_encoders_clean_data_matches_value_strategy(encoder_cls, handle_missing):
    """Error and return_nan must not add a missing sentinel level on clean data."""
    x_clean = pd.DataFrame({'cat': ['A', 'B', 'C']})
    expected = encoder_cls(handle_missing='value').fit_transform(x_clean)
    actual = encoder_cls(handle_missing=handle_missing).fit_transform(x_clean)

    assert actual.shape == (3, 2)
    pd.testing.assert_frame_equal(actual, expected)
    np.testing.assert_allclose(actual.to_numpy().mean(axis=0), np.zeros(2), atol=1e-12)


@pytest.mark.parametrize(
    'encoder_cls',
    [
        ce.SumEncoder,
        ce.HelmertEncoder,
        ce.BackwardDifferenceEncoder,
        ce.PolynomialEncoder,
    ],
)
def test_contrast_encoders_return_nan_excludes_missing_from_contrast_matrix(encoder_cls):
    """return_nan must build a k-level contrast matrix and map missing rows to NaN."""
    x_clean = pd.DataFrame({'cat': ['A', 'B']})
    expected_clean = encoder_cls(handle_missing='value').fit_transform(x_clean)

    # Fit with missing values present
    x_train_nan = pd.DataFrame({'cat': ['A', 'B', np.nan]})
    enc_with_nan = encoder_cls(handle_missing='return_nan')
    out_with_nan = enc_with_nan.fit_transform(x_train_nan)

    assert out_with_nan.shape == (3, 1)
    np.testing.assert_allclose(
        out_with_nan.iloc[:2].to_numpy(), expected_clean.to_numpy(), atol=1e-12
    )
    assert out_with_nan.iloc[2].isna().all()

    # Fit on clean data, transform data containing missing values
    enc_clean = encoder_cls(handle_missing='return_nan').fit(x_clean)
    out_test_nan = enc_clean.transform(x_train_nan)

    assert out_test_nan.shape == (3, 1)
    np.testing.assert_allclose(
        out_test_nan.iloc[:2].to_numpy(), expected_clean.to_numpy(), atol=1e-12
    )
    assert out_test_nan.iloc[2].isna().all()

    # Single real category plus NaN has k=1 (< 2) real levels -> 0 contrast columns
    x_single_nan = pd.DataFrame({'cat': ['A', np.nan]})
    out_single = encoder_cls(handle_missing='return_nan').fit_transform(x_single_nan)
    assert out_single.shape == (2, 0)


@pytest.mark.parametrize(
    'encoder_cls',
    [
        ce.SumEncoder,
        ce.HelmertEncoder,
        ce.BackwardDifferenceEncoder,
        ce.PolynomialEncoder,
    ],
)
@pytest.mark.parametrize('handle_unknown', ['value', 'indicator'])
def test_contrast_encoders_generated_names_avoid_passthrough_columns(encoder_cls, handle_unknown):
    """A passthrough column named like a generated column is kept as is."""
    X = pd.DataFrame(
        {'color': ['red', 'green', 'blue', 'red'], 'color_1': [10, 20, 30, 40]},
        index=[5, 3, 5, 1],
    )
    reference = encoder_cls(handle_unknown=handle_unknown).fit_transform(X[['color']])
    expected = reference.rename(columns={'color_1': 'color_1#'})
    expected['color_1'] = X['color_1']

    encoder = encoder_cls(cols=['color'], handle_unknown=handle_unknown)
    out = encoder.fit_transform(X)

    assert out.columns.is_unique
    pd.testing.assert_frame_equal(out, expected)
    np.testing.assert_array_equal(encoder.get_feature_names_out(), expected.columns)
    pd.testing.assert_frame_equal(encoder.transform(X.iloc[::-1]), expected.iloc[::-1])


@pytest.mark.parametrize(
    'encoder_cls',
    [
        ce.SumEncoder,
        ce.HelmertEncoder,
        ce.BackwardDifferenceEncoder,
        ce.PolynomialEncoder,
    ],
)
@pytest.mark.parametrize('cols', [['a', 'a_1'], ['a_1', 'a']])
def test_contrast_encoders_generated_names_avoid_other_encoded_columns(encoder_cls, cols):
    """An encoded column named like another column's output keeps both encodings."""
    X = pd.DataFrame({'a': ['x', 'y', 'z'], 'a_1': ['p', 'q', 'p']})
    expected = pd.concat(
        [
            encoder_cls().fit_transform(X[['a']]).rename(columns={'a_1': 'a_1#'}),
            encoder_cls().fit_transform(X[['a_1']]),
        ],
        axis=1,
    )

    encoder = encoder_cls(cols=cols)
    out = encoder.fit_transform(X)

    assert list(out.columns) == ['a_0', 'a_1#', 'a_1_0']
    pd.testing.assert_frame_equal(out, expected)
    np.testing.assert_array_equal(encoder.get_feature_names_out(), expected.columns)
