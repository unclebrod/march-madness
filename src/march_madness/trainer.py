"""Trainer class for March Madness modeling."""

import json
import logging
from abc import ABC, abstractmethod
from typing import Any, ClassVar

import polars as pl
from sklearn.pipeline import Pipeline

from march_madness.settings import OUTPUT_DIR
from march_madness.types import League

logger = logging.getLogger(__name__)


class Trainer(ABC):
    """Base trainer class."""

    model_name: ClassVar[str]

    def __init__(
        self,
        league: League = "M",
        study_name: str | None = None,
        pipeline: Pipeline | None = None,
        params: dict[str, Any] | None = None,
        *,
        use_best_params: bool = True,
    ) -> None:
        self.league = league
        self.pipeline = pipeline
        self.study_name = study_name
        self.path = OUTPUT_DIR / self.league / self.model_name
        self.params = (
            params if params is not None else (self.load_best_params(study_name=study_name) if use_best_params else {})
        )

    def load_best_params(self, study_name: str | None = None) -> dict[str, Any] | None:
        """Read saved parameters for this model version, returning None when the file is absent."""
        if study_name is None:
            return None
        path = self.path / study_name / "best_params.json"
        if not path.exists():
            return None
        with path.open(encoding="utf-8") as file:
            params: dict[str, Any] = json.load(file)
        logger.info("Loaded best parameters from %s", path)
        return params

    @abstractmethod
    def fit(self, frame: pl.DataFrame, **kwargs) -> None:
        """Method responsible for training the model."""
        pass

    @abstractmethod
    def predict(self, frame: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Method responsible for generating predictions."""
        pass
