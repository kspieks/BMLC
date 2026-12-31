"""
Tests for the Mordred featurizer and its preprocessing.

Most tests use a synthetic matrix with the real number of Mordred columns, so they run in
seconds. Three tests compute Mordred descriptors for a few molecules.

Run from the repository root with: uv run --group dev pytest
"""
import warnings

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from baseline_models.features import featurizers
from baseline_models.features.featurizers import calc_mordred_2d_fp, mordred_descriptor_names
from baseline_models.features.preprocessing import MinSupportFilter, make_preprocessor
from baseline_models.training import train_model
from baseline_models.utils.utils import load_models, save_models

N_COLUMNS = len(mordred_descriptor_names())

# columns of the synthetic matrix whose behavior is set by hand; all other columns are N(0, 1)
NORMAL, CONSTANT, ALL_NAN, ONE_MOLECULE, FOUR_MOLECULES, FIVE_MOLECULES, OUTLIER, HALF_NAN = range(8)


@pytest.fixture
def X():
    """100 'molecules' with columns that mimic the situations Mordred produces."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(100, N_COLUMNS))
    X[:, CONSTANT] = 8.145794560349659
    X[:, ALL_NAN] = np.nan
    for col, n_differing in ((ONE_MOLECULE, 1), (FOUR_MOLECULES, 4), (FIVE_MOLECULES, 5)):
        X[:, col] = 0.0
        X[:n_differing, col] = 1.0
    X[0, OUTLIER] = 1e6
    X[rng.random(100) < 0.5, HALF_NAN] = np.nan

    return X


def test_there_are_1613_descriptors():
    # the 2D set of mordredcommunity 2.1; a different count means the descriptor set changed
    assert N_COLUMNS == 1613
    assert len(set(mordred_descriptor_names())) == N_COLUMNS


# featurizer

def test_featurizer_returns_nan_not_inf_and_matches_a_direct_calculation():
    from mordred import Calculator, descriptors

    smiles = 'CCO'
    values = calc_mordred_2d_fp(smiles)
    direct = np.array([float(v) for v in Calculator(descriptors, ignore_3D=True)(featurizers.Chem.MolFromSmiles(smiles))])

    assert values.shape == (N_COLUMNS,)
    assert values.dtype == np.float64
    assert np.isnan(values).any()
    assert not np.isinf(values).any()
    np.testing.assert_array_equal(values, np.where(np.isfinite(direct), direct, np.nan))


def test_featurizer_turns_infinite_values_into_nan(monkeypatch):
    monkeypatch.setattr(featurizers, '_get_mordred_calculator', lambda: (lambda mol: [1.0, np.inf, -np.inf, np.nan]))

    np.testing.assert_array_equal(calc_mordred_2d_fp('C'), [1.0, np.nan, np.nan, np.nan])


def test_featurizer_raises_on_an_invalid_smiles_like_the_other_featurizers():
    with pytest.raises(TypeError):
        calc_mordred_2d_fp('this_is_not_a_smiles')


# minimum-support filter

def test_support_filter_keeps_columns_with_at_least_five_differing_molecules(X):
    keep = MinSupportFilter(min_support=5).fit(X).keep_

    assert keep[[NORMAL, FIVE_MOLECULES, OUTLIER, HALF_NAN]].all()
    assert not keep[[CONSTANT, ALL_NAN, ONE_MOLECULE, FOUR_MOLECULES]].any()


def test_every_retained_column_has_the_minimum_support_after_preprocessing(X):
    pipe = make_preprocessor('mordred').fit(X)
    kept = pipe.named_steps['min_support'].keep_
    counts = pipe.named_steps['min_support'].support_

    assert (counts[kept] >= 5).all()
    assert pipe.transform(X).shape[1] == kept.sum()


def test_support_filter_ignores_nan_when_finding_the_most_common_value():
    # 3 observed values of 1.0 and 97 NaN: no molecule differs from the most common value
    X = np.full((100, 2), np.nan)
    X[:3, 0] = 1.0
    X[:, 1] = np.arange(100)

    assert MinSupportFilter(min_support=1).fit(X).keep_.tolist() == [False, True]


def test_support_filter_rejects_a_matrix_with_a_different_width(X):
    filt = MinSupportFilter().fit(X)

    with pytest.raises(ValueError):
        filt.transform(X[:, :10])


# scaling, imputation and clipping

def test_zscore_uses_observed_values_only_and_nan_becomes_zero(X):
    pipe = make_preprocessor('mordred').fit(X)
    out = pipe.transform(X)
    kept = pipe.named_steps['min_support'].keep_
    col = np.flatnonzero(kept).tolist().index(HALF_NAN)
    missing = np.isnan(X[:, HALF_NAN])

    observed = out[~missing, col]
    assert abs(observed.mean()) < 1e-9
    assert abs(observed.std() - 1.0) < 1e-9
    assert (out[missing, col] == 0.0).all()


def test_statistics_come_from_the_training_molecules_only(X):
    train, other = X[:60], X[60:] + 1000.0
    pipe = make_preprocessor('mordred').fit(train)
    kept = pipe.named_steps['min_support'].keep_

    np.testing.assert_allclose(pipe.named_steps['zscore'].mean_, np.nanmean(train[:, kept], axis=0))
    # the shifted molecules do not change the fit, they just land far from the training mean
    assert np.abs(pipe.transform(other)).max() == 6.0


def test_values_are_clipped_to_the_requested_range(X):
    for clip in (6.0, 3.0):
        pipe = make_preprocessor('mordred', clip=clip).fit(X)
        new = X[:3].copy()
        new[0, NORMAL], new[1, NORMAL] = 1e9, -1e9
        out = pipe.transform(new)

        assert out[0, 0] == clip and out[1, 0] == -clip
        assert np.abs(pipe.transform(X)).max() == clip


def test_a_new_value_in_a_training_constant_column_cannot_blow_up(X):
    pipe = make_preprocessor('mordred').fit(X)
    new = X[:1].copy()
    new[0, CONSTANT] = 7.50899276

    out = pipe.transform(new)
    assert np.isfinite(out).all()
    assert np.abs(out).max() <= 6.0


def test_a_new_molecule_with_many_missing_values_is_finite(X):
    pipe = make_preprocessor('mordred').fit(X)
    new = np.full((1, N_COLUMNS), np.nan)

    assert (pipe.transform(new) == 0.0).all()


# descriptor-set check

def test_wrong_number_of_columns_is_rejected(X):
    pipe = make_preprocessor('mordred').fit(X)

    with pytest.raises(ValueError, match='Expected'):
        pipe.transform(X[:, :100])


def test_different_descriptor_names_are_rejected(X):
    pipe = make_preprocessor('mordred').fit(X)
    pipe.named_steps['descriptor_set'].column_names_ = pipe.named_steps['descriptor_set'].column_names_[::-1]

    with pytest.raises(ValueError, match='descriptor set'):
        pipe.transform(X)


def test_a_different_mordredcommunity_version_warns(X):
    pipe = make_preprocessor('mordred').fit(X)
    pipe.named_steps['descriptor_set'].mordred_version_ = '0.0.0'

    with pytest.warns(UserWarning, match='mordredcommunity 0.0.0'):
        pipe.transform(X)


def test_reaction_mode_uses_two_blocks_of_descriptors():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(30, 2 * N_COLUMNS))
    pipe = make_preprocessor('mordred', rxn_mode=True).fit(X)

    assert len(pipe.named_steps['descriptor_set'].column_names_) == 2 * N_COLUMNS
    assert pipe.transform(X).shape[0] == 30
    with pytest.raises(ValueError):
        make_preprocessor('mordred').fit(X)


# make_preprocessor

def test_other_featurizers_get_no_preprocessing():
    assert make_preprocessor('morgan') is None
    assert make_preprocessor('atompair+donorpair') is None


def test_mordred_cannot_be_combined_with_other_featurizers():
    with pytest.raises(ValueError, match='cannot be combined'):
        make_preprocessor('morgan+mordred')


# training and saving

def _data(n=80):
    rng = np.random.default_rng(2)
    X = rng.normal(size=(n, N_COLUMNS))
    X[rng.random(X.shape) < 0.1] = np.nan
    y = np.nan_to_num(X[:, 0]) * 2 + rng.normal(scale=0.1, size=n)
    splits = [[np.arange(0, 56), np.arange(56, 64), np.arange(64, 80)],
              [np.arange(24, 80), np.arange(16, 24), np.arange(0, 16)]]

    return X, y, splits


def test_each_split_gets_its_own_fitted_preprocessing():
    X, y, splits = _data()
    _, _, models, _ = train_model(Ridge(), X, y, splits, preprocessor=make_preprocessor('mordred'))

    assert len(models) == 2 and all(isinstance(m, Pipeline) for m in models)
    means = [m.named_steps['preprocess'].named_steps['zscore'].mean_ for m in models]
    assert means[0].shape != means[1].shape or not np.allclose(means[0], means[1])
    # the fitted model accepts the raw features, including NaN
    assert np.isfinite(models[0].predict(X)).all()


def test_without_a_preprocessor_the_models_are_not_wrapped():
    X, y, splits = _data()
    X = np.nan_to_num(X)
    _, _, models, _ = train_model(Ridge(), X, y, splits)

    assert all(isinstance(m, Ridge) for m in models)


def test_saved_models_predict_the_same_after_loading(tmp_path):
    X, y, splits = _data()
    _, _, models, _ = train_model(Ridge(), X, y, splits, preprocessor=make_preprocessor('mordred'))
    path = str(tmp_path / 'models.pkl')
    save_models(models, path)

    for original, loaded in zip(models, load_models(path)):
        np.testing.assert_array_equal(original.predict(X), loaded.predict(X))


def test_cloning_the_preprocessor_gives_an_unfitted_copy(X):
    fitted = make_preprocessor('mordred').fit(X)

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        copy = clone(fitted)

    assert not hasattr(copy.named_steps['min_support'], 'keep_')
