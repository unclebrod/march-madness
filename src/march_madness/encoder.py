"""Sklearn-compatible encoders with shared mappings across input columns."""

from numbers import Integral
from typing import Any, ClassVar, Self

import numpy as np
import polars as pl
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.utils.validation import check_is_fitted

ARRAY = pl.DataFrame | pl.Series | np.ndarray


def _as_frame(x: ARRAY) -> pl.DataFrame:
    """Normalize supported inputs to a two-dimensional Polars frame."""
    if isinstance(x, pl.DataFrame):
        return x
    if isinstance(x, pl.Series):
        return x.to_frame()
    if isinstance(x, np.ndarray):
        if x.ndim == 1:
            x = x.reshape(-1, 1)
        if x.ndim != 2:
            raise ValueError("Input must have one or two dimensions.")
        return pl.DataFrame(x, schema=[f"x{i}" for i in range(x.shape[1])], orient="row")
    raise TypeError("Input must be a Polars DataFrame, Series, or NumPy array.")


class EncoderMixin(TransformerMixin):
    """Share fitted-state checks, feature names, and mapping operations."""

    encoding_: dict[Any, int]
    _unknown_value: ClassVar[int | None] = None

    def _fit_input(self, x: ARRAY) -> tuple[pl.DataFrame, list]:
        frame = _as_frame(x)
        if frame.height == 0 or frame.width == 0:
            raise ValueError("Cannot fit an encoder on empty input.")
        # Learn one vocabulary across all input columns, not one per column.
        values = pl.concat([frame[col].rename("value") for col in frame.columns])
        if values.null_count() or (values.dtype.is_float() and values.is_nan().any()):
            raise ValueError("Fitting values cannot contain nulls or NaNs.")
        categories = values.unique().sort().to_list()
        return frame, categories

    def _set_features(self, x: ARRAY, frame: pl.DataFrame) -> None:
        self.n_features_in_ = frame.width
        if isinstance(x, (pl.DataFrame, pl.Series)):
            self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

    def _transform_input(self, x: ARRAY) -> pl.DataFrame:
        check_is_fitted(self, attributes=["encoding_"])
        frame = _as_frame(x)
        if frame.width != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} input columns; got {frame.width}.")
        if isinstance(x, (pl.DataFrame, pl.Series)) and hasattr(self, "feature_names_in_"):
            if frame.columns != self.feature_names_in_.tolist():
                raise ValueError("Input column names and order must match those used during fitting.")
        return frame

    @property
    def reverse_encoding(self) -> dict[int, Any]:
        """Return the fitted index-to-value mapping."""
        check_is_fitted(self, attributes=["encoding_"])
        return {index: value for value, index in self.encoding_.items()}

    @property
    def classes_(self) -> list:
        """Return fitted categories in index order, including reserved categories."""
        check_is_fitted(self, attributes=["encoding_"])
        return list(self.encoding_)

    def get_feature_names_out(
        self,
        input_features: list[str] | None = None,
    ) -> np.ndarray:
        """Return unchanged feature names for sklearn output containers.

        Parameters
        ----------
        input_features : array-like of str or None, optional
            Input names. Must match fitted names when available.

        Returns
        -------
        numpy.ndarray
            Names in transformed column order.
        """
        check_is_fitted(self, attributes=["encoding_"])
        fitted_names = getattr(self, "feature_names_in_", None)
        if input_features is not None:
            names = np.asarray(input_features, dtype=object)
            if names.ndim != 1 or len(names) != self.n_features_in_:
                raise ValueError("input_features must contain one name per fitted column.")
            if fitted_names is not None and names.tolist() != fitted_names.tolist():
                raise ValueError("input_features must match fitted column names and order.")
            return names
        if fitted_names is not None:
            return fitted_names.copy()
        return np.asarray([f"x{i}" for i in range(self.n_features_in_)], dtype=object)

    def transform(self, X: ARRAY) -> np.ndarray:
        """Encode values using the shared fitted mapping.

        Parameters
        ----------
        X : Polars DataFrame, Polars Series, or numpy.ndarray
            Input values with the fitted number and order of columns.

        Returns
        -------
        numpy.ndarray
            Two-dimensional integer indices. With ``set_output``, the selected
            output container is used instead.

        Raises
        ------
        ValueError
            If the schema differs or a sequential value is unsupported.
        """
        frame = self._transform_input(X)
        expressions = []
        for col in frame.columns:
            values = pl.col(col)
            if frame[col].dtype.is_float():
                values = values.fill_nan(None)
            if self._unknown_value is None:
                observed = frame.select(values.alias(col))[col].unique().to_list()
                unknown = [value for value in observed if value is None or value not in self.encoding_]
                if unknown:
                    raise ValueError(f"Unsupported values in {col!r}: {unknown}")
                expressions.append(values.replace_strict(self.encoding_, return_dtype=pl.Int64))
            else:
                expressions.append(
                    values.replace_strict(self.encoding_, default=self._unknown_value, return_dtype=pl.Int64)
                )
        return frame.select(expressions).to_numpy()

    def inverse_transform(self, X: ARRAY) -> np.ndarray:
        """Decode indices, mapping the reserved team index to a missing value.

        Parameters
        ----------
        X : Polars DataFrame, Polars Series, or numpy.ndarray
            Encoded indices with the fitted number of columns.

        Returns
        -------
        numpy.ndarray
            Two-dimensional decoded values.

        Raises
        ------
        ValueError
            If an index is missing or absent from the fitted mapping.
        """
        check_is_fitted(self, attributes=["encoding_"])
        frame = _as_frame(X)
        if frame.width != self.n_features_in_:
            raise ValueError(f"Expected {self.n_features_in_} input columns; got {frame.width}.")
        mapping = self.reverse_encoding
        for col in frame.columns:
            values = frame[col]
            if values.null_count() or any(v not in mapping for v in values.unique().to_list()):
                raise ValueError(f"Invalid encoded indices in {col!r}.")
        return frame.select(pl.col(col).replace_strict(mapping) for col in frame.columns).to_numpy()


class LabelEncoder(EncoderMixin, BaseEstimator):
    """Encode all columns with one vocabulary, reserving index 0 for unknowns.

    Notes
    -----
    Fitting rejects missing values. Transformation maps missing and unseen
    values to 0. Outputs are two-dimensional, including for Series inputs.
    """

    _unknown_value = 0

    def fit(self, X: ARRAY, y=None) -> Self:
        """Learn a shared categorical mapping.

        Parameters
        ----------
        X : Polars DataFrame, Polars Series, or numpy.ndarray
            Nonempty, nonmissing categorical values.
        y : Any, optional
            Ignored; accepted for sklearn compatibility.

        Returns
        -------
        Self
            Fitted encoder with sorted categories assigned indices from 1.
        """
        frame, categories = self._fit_input(X)
        self.encoding_ = {None: 0, **{value: index for index, value in enumerate(categories, start=1)}}
        self._set_features(X, frame)
        return self


class SequentialEncoder(EncoderMixin, BaseEstimator):
    """Encode sorted integer categories and reserve future values.

    Parameters
    ----------
    padding : int, default 1
        Number of consecutive values after the largest observed value to add.

    Notes
    -----
    Unsupported values raise rather than producing negative model indices.
    Gaps between observed values are compressed, preserving existing behavior.
    Outputs are two-dimensional, including for Series inputs.
    """

    def __init__(self, padding: int = 1) -> None:
        self.padding = padding

    def fit(self, X: ARRAY, y=None) -> Self:
        """Learn ordered indices and append future categories.

        Parameters
        ----------
        X : Polars DataFrame, Polars Series, or numpy.ndarray
            Nonempty, nonmissing integer categories, such as season years.
        y : Any, optional
            Ignored; accepted for sklearn compatibility.

        Returns
        -------
        Self
            Fitted encoder including the padded categories.

        Raises
        ------
        ValueError
            If padding is not a nonnegative integer or categories are not integers.
        """
        if isinstance(self.padding, bool) or not isinstance(self.padding, Integral) or self.padding < 0:
            raise ValueError("padding must be a nonnegative integer.")
        frame, categories = self._fit_input(X)
        if any(isinstance(value, bool) or not isinstance(value, Integral) for value in categories):
            raise ValueError("Sequential categories must be integers.")
        categories += [categories[-1] + i for i in range(1, self.padding + 1)]
        self.encoding_ = {value: index for index, value in enumerate(categories)}
        self._set_features(X, frame)
        return self
