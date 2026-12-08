"""Encoder classes."""

from abc import ABC, abstractmethod
from pathlib import Path
from typing import ClassVar, Self
from sklearn.base import BaseEstimator, TransformerMixin

import dill as pickle
import numpy as np
import polars as pl

from march_madness.log import logger
from march_madness.settings import OUTPUT_DIR

ARRAY = pl.DataFrame | pl.Series | np.ndarray


def _convert_to_numpy(x: ARRAY) -> np.ndarray:
    if isinstance(x, pl.DataFrame | pl.Series):
        x_arr = x.to_numpy()
    elif isinstance(x, np.ndarray):
        x_arr = x
    else:
        raise TypeError("Input must be a Polars DataFrame, Series, or NumPy array.")
    return x_arr


class EncoderMixin:
    """Encoder mixin class."""

    def __init__(self) -> None:
        self.encoding_ = {}

    @property
    def reverse_encoding(self) -> dict:
        return {val: i for i, val in self.encoding_.items()}

    @property
    def classes_(self) -> list:
        return list(self.encoding_.keys())

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return np.vectorize(self.reverse_encoding.get)(x)


class LabelEncoder(BaseEstimator, TransformerMixin, EncoderMixin):
    """Label encoder for categorical variables."""

    def fit(self, x: ARRAY) -> Self:
        x_arr = _convert_to_numpy(x)
        arr = np.sort(np.unique(x_arr)).tolist()
        self.encoding_ = dict(zip([None] + arr, range(0, len(arr) + 1), strict=False))
        return self

    def transform(self, x: ARRAY) -> np.ndarray:
        if isinstance(x, pl.DataFrame):
            x_transform = x.with_columns(
                *[pl.col(col).replace_strict(self.encoding_, default=0) for col in x.columns]
            ).to_numpy()
        elif isinstance(x, pl.Series):
            x_transform = x.replace_strict(self.encoding_, default=0).to_numpy()
        elif isinstance(x, np.ndarray):
            x_transform = np.vectorize(self.encoding_.get)(x)
        else:
            raise TypeError("Input must be a Polars DataFrame, Series, or NumPy array.")
        return x_transform


class SequentialEncoder(BaseEstimator, TransformerMixin, EncoderMixin):
    """Sequential encoder for ordinal, numerical variables."""

    def __init__(self, padding: int = 1) -> None:
        self.padding = padding

    def fit(self, x: ARRAY) -> Self:
        x_arr = _convert_to_numpy(x)
        arr = np.sort(np.unique(x_arr)).tolist()
        arr_max = max(arr)
        arr += [arr_max + i for i in range(1, self.padding + 1)]
        self.encoding_ = dict(zip(arr, range(len(arr)), strict=False))
        return self

    def transform(self, x: ARRAY) -> np.ndarray:
        if isinstance(x, pl.DataFrame):
            x_transform = x.with_columns(
                *[pl.col(col).replace_strict(self.encoding_, default=-1) for col in x.columns]
            ).to_numpy()
        elif isinstance(x, pl.Series):
            x_transform = x.replace_strict(self.encoding_, default=-1).to_numpy()
        elif isinstance(x, np.ndarray):
            x_transform = np.vectorize(self.encoding_.get)(x)
        else:
            raise TypeError("Input must be a Polars DataFrame, Series, or NumPy array.")
        return x_transform
