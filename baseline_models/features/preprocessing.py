"""
Preprocessing for Mordred descriptors.

The featurizer in featurizers.py returns raw descriptors with NaN wherever Mordred could
not compute a value. Models need numbers that do not depend on how many molecules happen
to be in a data set, so the steps below are fit on the training molecules of each split
and then reused unchanged for validation molecules, test molecules and new molecules.
Every fitted step is stored inside the model (an sklearn Pipeline), so a saved model
applies the same preprocessing at prediction time.

Steps, in order:
    1. Check that the columns are the descriptor set the preprocessing was fit on.
    2. Drop columns in which fewer than `min_support` training molecules differ from the
       most common value. A column that singles out one or a few training molecules
       cannot support an estimate, and clipping does not fix that: the clipped column
       still marks the same molecules. This also removes constant and all-NaN columns.
    3. z-score with the mean and standard deviation of the observed (non-NaN) training
       values. Imputed values are not observations, so they are left out of the
       statistics; including them would shrink the standard deviation by a factor that
       depends on the fraction missing.
    4. Replace NaN with 0, which is the training mean after z-scoring. This asserts
       nothing about the molecule: it is treated as an average molecule for that column.
    5. Clip to +-`clip` standard deviations. This caps the leverage of a molecule with an
       extreme descriptor value, which otherwise can dominate linear and kernel models.

The same steps are applied to every model type, including tree models, so that every
model sees the same features.

Design follows fastprop's `standard_scale` (fit on the training split, reuse the stored
statistics, NaN becomes the mean) with two changes: the variance uses observed values only
as in CheMeleon's feature statistics, and the clip is on by default as in CheMeleon's
Mordred baselines.
    fastprop:  https://github.com/JacksonBurns/fastprop/blob/4a93eeeb0841d79272121926b5697e0fe7fd4956/fastprop/data.py#L85-L118
    CheMeleon: https://github.com/JacksonBurns/chemeleon/blob/b5e5bd88a7070c3f278e7e65e85b792617bf125c/models/rf_mordred/evaluate.py#L181-L191
"""
import warnings
from importlib.metadata import version

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from .featurizers import mordred_descriptor_names


def _column_names(rxn_mode):
    """Column names of the feature matrix: one block of descriptors, or two blocks for reactions."""
    names = mordred_descriptor_names()
    return names + names if rxn_mode else names


class DescriptorSetCheck(BaseEstimator, TransformerMixin):
    """
    Record the descriptor set at fit time and refuse a matrix from a different one.

    The descriptors in a Mordred calculator depend on the installed mordredcommunity
    version. A different set would shift the columns and silently give wrong predictions.

    Args:
        rxn_mode: whether the matrix holds reaction features (reactant block, then
            product-minus-reactant block).
    """

    def __init__(self, rxn_mode=False):
        self.rxn_mode = rxn_mode

    def fit(self, X, y=None):
        self.column_names_ = _column_names(self.rxn_mode)
        self.mordred_version_ = version("mordredcommunity")
        self._check_width(X)

        return self

    def transform(self, X):
        self._check_width(X)
        if _column_names(self.rxn_mode) != self.column_names_:
            raise ValueError("The installed Mordred descriptor set differs from the one this "
                             "model was fit on, so the columns do not line up.")
        installed = version("mordredcommunity")
        if installed != self.mordred_version_:
            warnings.warn(f"This model was fit with mordredcommunity {self.mordred_version_} "
                          f"but {installed} is installed. Descriptor values may differ.")

        return X

    def _check_width(self, X):
        if X.shape[1] != len(self.column_names_):
            raise ValueError(f"Expected {len(self.column_names_)} Mordred columns, "
                             f"got {X.shape[1]}.")


class MinSupportFilter(BaseEstimator, TransformerMixin):
    """
    Keep the columns in which at least `min_support` training molecules differ from the
    most common value. NaN values are ignored when finding the most common value.

    Args:
        min_support: minimum number of non-NaN training values that differ from the most
            common value.
    """

    def __init__(self, min_support=5):
        self.min_support = min_support

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.support_ = np.zeros(X.shape[1], dtype=int)
        for j in range(X.shape[1]):
            observed = X[:, j][~np.isnan(X[:, j])]
            if len(observed):
                self.support_[j] = len(observed) - np.unique(observed, return_counts=True)[1].max()
        self.keep_ = self.support_ >= self.min_support

        return self

    def transform(self, X):
        if X.shape[1] != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} columns, got {X.shape[1]}.")

        return X[:, self.keep_]


def make_preprocessor(featurizer, rxn_mode=False, min_support=5, clip=6.0):
    """
    Create the unfitted preprocessing pipeline for a featurizer.

    Args:
        featurizer: name of the featurizer, as in create_features.
        rxn_mode: whether the features describe reactions.
        min_support: see MinSupportFilter.
        clip: the z-scores are clipped to the range [-clip, clip].

    Returns:
        An sklearn Pipeline for the 'mordred' featurizer, otherwise None because the
        other featurizers need no preprocessing.
    """
    names = featurizer.split('+')
    if 'mordred' not in names:
        return None
    if len(names) > 1:
        raise ValueError("The 'mordred' featurizer cannot be combined with other featurizers.")

    return Pipeline([
        ('descriptor_set', DescriptorSetCheck(rxn_mode=rxn_mode)),
        ('min_support', MinSupportFilter(min_support=min_support)),
        # StandardScaler ignores NaN when computing the mean and standard deviation
        ('zscore', StandardScaler()),
        ('fill_missing', SimpleImputer(strategy='constant', fill_value=0.0)),
        ('clip', FunctionTransformer(np.clip, kw_args={'a_min': -clip, 'a_max': clip})),
    ])
