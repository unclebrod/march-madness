"""Points per possession probabilistic model."""

import logging
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import polars as pl
from jax import Array
from jax.nn import softplus
from optuna.trial import BaseTrial
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from march_madness.encoder import LabelEncoder, SequentialEncoder
from march_madness.loader import DataLoader, Files, derive_recency_age_days
from march_madness.models.numpyro_model import NumpyroModel
from march_madness.trainer import Trainer
from march_madness.types import League

logger = logging.getLogger(__name__)

PPP_BEST_PARAMS_STUDY_NAME = "v1"

PPP_NUMERIC_UNSCALED_COLUMNS = [
    "is_ncaa_tourney",
    "is_conf_tourney",
    "b2b_diff",
    "2in3_diff",
    "3in4_diff",
    "4in5_diff",
    "b2b_diff_abs",
    "2in3_diff_abs",
    "3in4_diff_abs",
    "4in5_diff_abs",
]
PPP_NUMERIC_SCALED_COLUMNS = [
    # Opting for day_num and day_num_sq instead because they are simpler and avoid potential issues with normalization
    # "days_into_season_norm",
    # "days_into_season_norm_sq",
    "day_num",
    "day_num_sq",
    "log_travel_distance_diff",
    "log_elevation_change_diff",
    "b2b_total",
    "2in3_total",
    "3in4_total",
    "4in5_total",
]
PPP_SHARED_CONTEXT_COLUMNS = [
    "is_ncaa_tourney",
    "is_conf_tourney",
    "day_num",
    "day_num_sq",
    # Opting for day_num and day_num_sq instead because they are simpler and avoid potential issues with normalization
    # "days_into_season_norm",
    # "days_into_season_norm_sq",
    "b2b_total",
    "2in3_total",
    "3in4_total",
    "4in5_total",
    "b2b_diff_abs",
    "2in3_diff_abs",
    "3in4_diff_abs",
    "4in5_diff_abs",
]
PPP_RELATIVE_CONTEXT_COLUMNS = [
    "b2b_diff",
    "2in3_diff",
    "3in4_diff",
    "4in5_diff",
    "log_travel_distance_diff",
    "log_elevation_change_diff",
]

# Inputs shared by training and prediction; observations, recency ages,
# and reporting metadata stay outside the preprocessor.
PPP_FEATURE_COLUMNS = [
    *PPP_NUMERIC_UNSCALED_COLUMNS,
    *PPP_NUMERIC_SCALED_COLUMNS,
    "season",
    "team1_id",
    "team2_id",
    "minutes",
    "team1_home",
    "team2_home",
]


def filter_ppp_frame(frame: pl.DataFrame) -> pl.DataFrame:
    filter_columns = [
        "team1_score",
        "team2_score",
        "avg_poss",
        "season",
        "team1_id",
        "team2_id",
    ]
    filtered_frame = frame.filter(*(pl.col(col).is_not_null() for col in filter_columns if col in frame.columns))
    removed_rows = len(frame) - len(filtered_frame)
    removed_percentage = removed_rows / len(frame) if len(frame) > 0 else 0
    logger.info(
        "Removed %s rows with missing values (%.2f%).",
        removed_rows,
        removed_percentage,
    )
    return filtered_frame


def get_ppp_optuna_params(trial: BaseTrial) -> dict[str, Any]:
    return {
        "half_life_days": trial.suggest_float("half_life_days", 1.0, 180.0),
        "beta_ppp_shared_std": trial.suggest_float("beta_ppp_shared_std", 0.01, 0.5),
        "beta_ppp_relative_std": trial.suggest_float("beta_ppp_relative_std", 0.01, 0.5),
        "beta_pace_std": trial.suggest_float("beta_pace_std", 0.01, 0.5),
        "offense_global_mean_std": trial.suggest_float("offense_global_mean_std", 0.1, 1),
        "defense_global_mean_std": trial.suggest_float("defense_global_mean_std", 0.1, 1),
        "pace_global_mean_std": trial.suggest_float("pace_global_mean_std", 0.1, 1),
        "sigma_offense_season_rate": trial.suggest_float("sigma_offense_season_rate", 10.0, 20.0),
        "sigma_defense_season_rate": trial.suggest_float("sigma_defense_season_rate", 10.0, 20.0),
        "sigma_pace_season_rate": trial.suggest_float("sigma_pace_season_rate", 1.0, 15.0),
        "sigma_offense_team_rate": trial.suggest_float("sigma_offense_team_rate", 0.1, 2.0),
        "sigma_defense_team_rate": trial.suggest_float("sigma_defense_team_rate", 0.1, 2.0),
        "sigma_pace_team_rate": trial.suggest_float("sigma_pace_team_rate", 0.1, 2.0),
        "hca_team_mu_mean": trial.suggest_float("hca_team_mu_mean", 0.0, 0.1),
        "hca_team_mu_std": trial.suggest_float("hca_team_mu_std", 0.01, 0.05),
        "hca_team_std": trial.suggest_float("hca_team_std", 0.01, 0.1),
        "phi_score_rate": trial.suggest_float("phi_score_rate", 0.01, 2.0),
    }


def make_ppp_pipeline(*, season_padding: int = 0) -> Pipeline:
    """Create a pipeline for points per possession modeling."""

    # We want to keep relative context columns separate from shared context columns for scaling purposes.
    relative_scaled_columns = [x for x in PPP_NUMERIC_SCALED_COLUMNS if x in PPP_RELATIVE_CONTEXT_COLUMNS]
    shared_scaled_columns = [x for x in PPP_NUMERIC_SCALED_COLUMNS if x not in PPP_RELATIVE_CONTEXT_COLUMNS]

    # Define these sub-pipelines here for readability
    shared_numeric_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="mean",
                    keep_empty_features=True,
                ),
            ),
            ("scale", StandardScaler()),
        ]
    )
    relative_numeric_pipeline = Pipeline(
        [
            (
                "impute",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0,
                    keep_empty_features=True,
                ),
            ),
            # Preserve transform(-x) == -transform(x).
            ("scale", StandardScaler(with_mean=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            (
                "numeric_unscaled",
                SimpleImputer(
                    strategy="constant",
                    fill_value=0,
                    keep_empty_features=True,
                ),
                PPP_NUMERIC_UNSCALED_COLUMNS,
            ),
            ("shared_numeric", shared_numeric_pipeline, shared_scaled_columns),
            ("relative_numeric", relative_numeric_pipeline, relative_scaled_columns),
            ("season", SequentialEncoder(padding=season_padding), ["season"]),
            ("teams", LabelEncoder(), ["team1_id", "team2_id"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="polars")


class SummaryStats(BaseModel):
    """Flat posterior summaries, ordered by the site's non-draw dimensions."""

    mean: list[float]
    std: list[float]
    percentile_0025: list[float]
    percentile_0500: list[float]
    percentile_0975: list[float]


def summarize_samples(site_samples: Array) -> SummaryStats:
    """Summarize draws of a scalar, vector, or higher-dimensional site.

    Parameters
    ----------
    site_samples : Array
        Values with a nonempty leading draw axis. Remaining dimensions are
        flattened in row-major order for alignment with report labels.

    Returns
    -------
    SummaryStats
        Means, population standard deviations, and linearly interpolated
        2.5th, 50th, and 97.5th percentiles.

    Raises
    ------
    ValueError
        If the input has no draws or no values per draw.
    """
    values = jnp.asarray(site_samples)
    if values.ndim == 0 or values.shape[0] == 0 or values.size == 0:
        raise ValueError("Posterior summaries require a nonempty leading draw axis.")
    values = values.reshape(values.shape[0], -1)
    lower, median, upper = jnp.quantile(values, jnp.array([0.025, 0.5, 0.975]), axis=0)
    return SummaryStats(
        mean=values.mean(axis=0).tolist(),
        std=values.std(axis=0, ddof=0).tolist(),
        percentile_0025=lower.tolist(),
        percentile_0500=median.tolist(),
        percentile_0975=upper.tolist(),
    )


@dataclass
class PointsPerPossessionData:
    context_shared: jnp.ndarray  # fixed effects, directionally invariant
    context_relative: jnp.ndarray  # fixed effects, relative to team1 vs team2

    n_teams: int | None  # number of unique teams
    n_seasons: int | None  # number of unique seasons

    season: jnp.ndarray  # season encoding
    team1: jnp.ndarray  # team1 encoding
    team2: jnp.ndarray  # team2 encoding

    minutes: jnp.ndarray  # game minutes
    team1_home: jnp.ndarray  # is team1 the home team
    team2_home: jnp.ndarray  # is team2 the home team

    avg_poss: jnp.ndarray | None  # average possessions of the game
    team1_score: jnp.ndarray | None  # team1's score
    team2_score: jnp.ndarray | None  # team2's score

    age_days: jnp.ndarray | None = None  # age relative to the latest training game within each season


@dataclass(kw_only=True, slots=True)
class PointsPerPossessionInference:
    """Posterior reports grouped by parameter dimensions and fitting games."""

    coef_frame: pl.DataFrame
    season_coef_frame: pl.DataFrame
    team_coef_frame: pl.DataFrame
    season_team_coef_frame: pl.DataFrame
    game_outputs_frame: pl.DataFrame

    def save(self, directory: str | Path) -> None:
        """Write the five report frames as CSV files.

        Parameters
        ----------
        directory : str or Path
            Destination directory, created if missing. Existing report files
            are overwritten.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        reports = {
            "coefs.csv": self.coef_frame,
            "season_coefs.csv": self.season_coef_frame,
            "team_coefs.csv": self.team_coef_frame,
            "season_team_coefs.csv": self.season_team_coef_frame,
            "game_outputs.csv": self.game_outputs_frame,
        }
        for filename, report in reports.items():
            report.write_csv(directory / filename)


class PointsPerPossessionModel(NumpyroModel):
    name = "ppp"

    def model(
        self,
        data: PointsPerPossessionData,
        beta_ppp_shared_std: float = 0.05,
        beta_ppp_relative_std: float = 0.05,
        beta_pace_std: float = 0.05,
        offense_global_mean_std: float = 0.3,
        defense_global_mean_std: float = 0.1,
        pace_global_mean_std: float = 0.3,
        sigma_offense_season_rate: float = 10.0,
        sigma_defense_season_rate: float = 10.0,
        sigma_pace_season_rate: float = 10.0,
        sigma_offense_team_rate: float = 1.0,
        sigma_defense_team_rate: float = 1.0,
        sigma_pace_team_rate: float = 1.0,
        hca_team_mu_mean: float = 0.02,
        hca_team_mu_std: float = 0.01,
        hca_team_std: float = 0.02,
        phi_score_rate: float = 0.05,
        half_life_days: float | None = None,
    ) -> None:

        if half_life_days is not None and not (math.isfinite(half_life_days) and half_life_days > 0):
            raise ValueError("`half_life_days` must be finite and positive.")

        scale = 1.0
        if half_life_days is not None and data.age_days is not None:
            weights = jnp.exp2(-data.age_days / half_life_days)
            scale = jnp.maximum(weights, jnp.finfo(weights.dtype).tiny)

        # ---- Fixed effects matrices ----
        n_games = data.context_shared.shape[0]
        n_context_shared = data.context_shared.shape[1]
        n_context_relative = data.context_relative.shape[1]

        # Separate scales allow independent regularization of common and relative effects.
        beta_ppp_shared = numpyro.sample(
            "beta_ppp_shared", dist.Normal(0, beta_ppp_shared_std).expand((n_context_shared,))
        )
        beta_ppp_relative = numpyro.sample(
            "beta_ppp_relative", dist.Normal(0, beta_ppp_relative_std).expand((n_context_relative,))
        )
        # Shared pace must remain unchanged when the two teams are swapped.
        beta_pace = numpyro.sample("beta_pace", dist.Normal(0, beta_pace_std).expand((n_context_shared,)))

        fixed_effects_ppp_shared = jnp.dot(data.context_shared, beta_ppp_shared)
        fixed_effects_ppp_relative = jnp.dot(data.context_relative, beta_ppp_relative)
        fixed_effects_pace = jnp.dot(data.context_shared, beta_pace)

        # ---- Global means & standard deviations for each offense, defense, and pace ----
        offense_global_mean = numpyro.sample("offense_global_mean", dist.Normal(0, offense_global_mean_std))
        defense_global_mean = numpyro.sample("defense_global_mean", dist.Normal(0, defense_global_mean_std))
        pace_global_mean = numpyro.sample("pace_global_mean", dist.Normal(1.5, pace_global_mean_std))

        sigma_offense_season = numpyro.sample("sigma_offense_season", dist.Exponential(sigma_offense_season_rate))
        sigma_defense_season = numpyro.sample("sigma_defense_season", dist.Exponential(sigma_defense_season_rate))
        sigma_pace_season = numpyro.sample("sigma_pace_season", dist.Exponential(sigma_pace_season_rate))

        sigma_offense_team = numpyro.sample("sigma_offense_team", dist.HalfNormal(sigma_offense_team_rate))
        sigma_defense_team = numpyro.sample("sigma_defense_team", dist.HalfNormal(sigma_defense_team_rate))
        sigma_pace_team = numpyro.sample("sigma_pace_team", dist.HalfNormal(sigma_pace_team_rate))

        # ---- Season-specific means for each offense, defense, and pace ----
        offense_season_rw = numpyro.sample(
            "offense_season_rw",
            dist.GaussianRandomWalk(sigma_offense_season, num_steps=data.n_seasons),
        )
        defense_season_rw = numpyro.sample(
            "defense_season_rw",
            dist.GaussianRandomWalk(sigma_defense_season, num_steps=data.n_seasons),
        )
        pace_season_rw = numpyro.sample(
            "pace_season_rw",
            dist.GaussianRandomWalk(sigma_pace_season, num_steps=data.n_seasons),
        )

        # Center season means to assist with identifiability
        offense_season_mean = offense_global_mean + offense_season_rw - offense_season_rw.mean()
        defense_season_mean = defense_global_mean + defense_season_rw - defense_season_rw.mean()
        pace_season_mean = pace_global_mean + pace_season_rw - pace_season_rw.mean()

        # ---- Team-specific offense, defense, and pace ratings as deviations from the mean ----
        with numpyro.plate("teams", data.n_teams):
            offense_team_rw = numpyro.sample(
                "offense_team_rw",
                dist.GaussianRandomWalk(sigma_offense_team, num_steps=data.n_seasons),
            )
            defense_team_rw = numpyro.sample(
                "defense_team_rw",
                dist.GaussianRandomWalk(sigma_defense_team, num_steps=data.n_seasons),
            )
            pace_team_rw = numpyro.sample(
                "pace_team_rw",
                dist.GaussianRandomWalk(sigma_pace_team, num_steps=data.n_seasons),
            )

        # Center team deltas to assist with identifiability
        offense_team_delta = offense_team_rw - offense_team_rw.mean(axis=0, keepdims=True)
        defense_team_delta = defense_team_rw - defense_team_rw.mean(axis=0, keepdims=True)
        pace_team_delta = pace_team_rw - pace_team_rw.mean(axis=0, keepdims=True)

        # ---- Home court advantage, per team ----
        hca_team_mu = numpyro.sample("hca_team_mu", dist.Normal(hca_team_mu_mean, hca_team_mu_std))
        with numpyro.plate("teams", data.n_teams):
            hca_team = numpyro.sample("hca_team", dist.Normal(hca_team_mu, hca_team_std))

        # ---- Combine offense, defense, and pace components ----
        offense = offense_season_mean + offense_team_delta
        defense = defense_season_mean + defense_team_delta
        pace = pace_season_mean + pace_team_delta

        # ---- Team-level ratings for offense, defense, and pace ----
        team1_offense = offense[data.team1, data.season]
        team2_offense = offense[data.team2, data.season]
        team1_defense = defense[data.team1, data.season]
        team2_defense = defense[data.team2, data.season]
        team1_pace = pace[data.team1, data.season]
        team2_pace = pace[data.team2, data.season]

        # ---- Expected points per possession for each team ----
        team1_ppp = softplus(
            team1_offense
            - team2_defense
            + fixed_effects_ppp_shared
            + fixed_effects_ppp_relative
            + (hca_team[data.team1] * data.team1_home)
        )
        team2_ppp = softplus(
            team2_offense
            - team1_defense
            + fixed_effects_ppp_shared
            - fixed_effects_ppp_relative
            + (hca_team[data.team2] * data.team2_home)
        )

        # ---- Expected pace, possessions, and scores ----
        pace = softplus(((team1_pace + team2_pace) / 2) + fixed_effects_pace)
        possessions = softplus(pace * data.minutes)
        team1_score = softplus(team1_ppp * possessions)
        team2_score = softplus(team2_ppp * possessions)

        # ---- Likelihood functions for possessions and scores ----
        phi_score = numpyro.sample("phi_score", dist.Exponential(phi_score_rate))

        with numpyro.plate("games", size=n_games):
            with numpyro.handlers.scale(scale=scale):
                numpyro.sample("possessions", dist.Poisson(possessions), obs=data.avg_poss)
                numpyro.sample("team1_score", dist.NegativeBinomial2(team1_score, phi_score), obs=data.team1_score)
                numpyro.sample("team2_score", dist.NegativeBinomial2(team2_score, phi_score), obs=data.team2_score)

        # ---- Deterministic outputs for inference ----
        numpyro.deterministic("team1_ppp", team1_ppp)
        numpyro.deterministic("team2_ppp", team2_ppp)
        numpyro.deterministic("pace", pace)
        numpyro.deterministic("team1_score_mean", team1_score)
        numpyro.deterministic("team2_score_mean", team2_score)
        numpyro.deterministic("possessions_mean", possessions)


class PointsPerPossessionTrainer(Trainer):
    """Trainer for the Points Per Possession model."""

    model_name: ClassVar[str] = "ppp"

    def __init__(
        self,
        league: League = "M",
        seed: int = 42,
        season_padding: int = 0,
        study_name: str | None = None,
        **kwargs,
    ) -> None:
        self.model = PointsPerPossessionModel()
        self.seed = seed
        self.fit_frame_: pl.DataFrame | None = None
        super().__init__(
            league=league,
            pipeline=make_ppp_pipeline(season_padding=season_padding),
            study_name=study_name if study_name is not None else f"ppp_{league}_{PPP_BEST_PARAMS_STUDY_NAME}",
            **kwargs,
        )

    def fit(
        self,
        frame: pl.DataFrame,
        **kwargs,
    ) -> None:
        observation_frame = frame.pipe(filter_ppp_frame).pipe(derive_recency_age_days)
        feature_frame = self.pipeline.fit_transform(observation_frame.select(PPP_FEATURE_COLUMNS))
        data = self.generate_data(
            feature_frame=feature_frame,
            observation_frame=observation_frame,
        )
        rng_key = jax.random.key(self.seed)
        self.model.fit_svi(
            data=data,
            rng_key=rng_key,
            model_kwargs=self.params,
            **kwargs,
        )
        self.fit_frame_ = observation_frame.clone()

    def predict(self, frame: pl.DataFrame, **kwargs) -> pl.DataFrame:
        """Return point forecasts and interval summaries, with one row per game.

        Score, possession, spread, and total means use conditional expectations;
        their medians and intervals use predictive outcomes. PPP and pace
        summaries describe the modeled quantities rather than realized outcomes.
        """
        predict_frame = self.pipeline.transform(frame.select(PPP_FEATURE_COLUMNS))
        data = self.generate_data(feature_frame=predict_frame)
        rng_key = jax.random.key(self.seed)
        samples = self.model.predict(
            data=data,
            rng_key=rng_key,
            model_kwargs=self.params,
            **kwargs,
        )
        select_columns = [
            "ID",
            "season",
            "team1_id",
            "team1_name",
            "team2_id",
            "team2_name",
        ]
        team1_score_draws = samples["team1_score"]
        team2_score_draws = samples["team2_score"]
        team1_win_prob = (team1_score_draws > team2_score_draws).mean(axis=0)
        team2_win_prob = (team2_score_draws > team1_score_draws).mean(axis=0)
        non_tie_prob = team1_win_prob + team2_win_prob

        def summarize(name, draws, mean_draws=None) -> list[pl.Series]:
            """Summarize paired draws, optionally using conditional means."""
            mean = (draws if mean_draws is None else mean_draws).mean(axis=0)
            lower, median, upper = jnp.quantile(draws, jnp.array([0.025, 0.5, 0.975]), axis=0)
            return [
                pl.Series(f"{name}_{suffix}", values.tolist())
                for suffix, values in (("mean", mean), ("0500", median), ("0025", lower), ("0975", upper))
            ]

        summaries = [
            pl.Series("team1_win_prob_mean", (team1_win_prob / non_tie_prob).tolist()),
            pl.Series("team2_win_prob_mean", (team2_win_prob / non_tie_prob).tolist()),
        ]
        for name in ("team1_score", "team2_score", "possessions"):
            summaries.extend(summarize(name, samples[name], samples[f"{name}_mean"]))
        for name in ("team1_ppp", "team2_ppp", "pace"):
            summaries.extend(summarize(name, samples[name]))
        summaries.extend(
            summarize(
                "spread",
                team1_score_draws - team2_score_draws,
                samples["team1_score_mean"] - samples["team2_score_mean"],
            )
        )
        summaries.extend(
            summarize(
                "total",
                team1_score_draws + team2_score_draws,
                samples["team1_score_mean"] + samples["team2_score_mean"],
            )
        )
        return frame.select(*[x for x in select_columns if x in frame.columns]).with_columns(summaries)

    def generate_data(
        self,
        feature_frame: pl.DataFrame,
        *,
        observation_frame: pl.DataFrame | None = None,
    ) -> PointsPerPossessionData:
        team_encoder = self.pipeline.named_transformers_["teams"]
        season_encoder = self.pipeline.named_transformers_["season"]

        return PointsPerPossessionData(
            context_shared=feature_frame.select(PPP_SHARED_CONTEXT_COLUMNS).to_jax(),
            context_relative=feature_frame.select(PPP_RELATIVE_CONTEXT_COLUMNS).to_jax(),
            n_teams=len(team_encoder.classes_),
            n_seasons=len(season_encoder.classes_),
            season=feature_frame["season"].to_jax(),
            team1=feature_frame["team1_id"].to_jax(),
            team2=feature_frame["team2_id"].to_jax(),
            minutes=feature_frame["minutes"].to_jax(),
            team1_home=feature_frame["team1_home"].to_jax(),
            team2_home=feature_frame["team2_home"].to_jax(),
            avg_poss=observation_frame["avg_poss"].to_jax() if observation_frame is not None else None,
            team1_score=observation_frame["team1_score"].to_jax() if observation_frame is not None else None,
            team2_score=observation_frame["team2_score"].to_jax() if observation_frame is not None else None,
            age_days=observation_frame["age_days"].to_jax() if observation_frame is not None else None,
        )

    def infer(self) -> PointsPerPossessionInference:
        """Summarize posterior parameters, latent ratings, and fitting games.

        Returns
        -------
        PointsPerPossessionInference
            Long-format reports with means, standard deviations, and credible
            intervals. Derived ratings remain on the latent predictor scale;
            game intervals describe expected values, not realized outcomes.

        Raises
        ------
        RuntimeError
            If posterior draws, fitted encoders, or the fitting frame are absent,
            or required deterministic sites were not retained by the guide.
        ValueError
            If posterior dimensions do not match the encoders or fitting frame.

        Notes
        -----
        No inference is rerun and no files are written. Unknown-team rows and
        padded seasons are retained, including in the model's centering formulas.
        """
        posterior = self.model.posterior
        if posterior is None:
            raise RuntimeError("Fit the model before requesting inference reports.")
        if self.fit_frame_ is None:
            raise RuntimeError("Inference reports require the original filtered fitting frame; fit the trainer first.")
        if not hasattr(self.pipeline, "named_transformers_"):
            raise RuntimeError("Inference reports require fitted team and season encoders.")
        encoders = self.pipeline.named_transformers_
        if any(name not in encoders or not hasattr(encoders[name], "encoding_") for name in ("teams", "season")):
            raise RuntimeError("Inference reports require fitted team and season encoders.")
        team_ids = encoders["teams"].classes_
        seasons = encoders["season"].classes_
        n_teams, n_seasons = len(team_ids), len(seasons)
        fit_frame = self.fit_frame_
        samples = posterior.samples

        coefficient_sites = {
            "beta_ppp_shared": ("ppp", PPP_SHARED_CONTEXT_COLUMNS),
            "beta_ppp_relative": ("ppp", PPP_RELATIVE_CONTEXT_COLUMNS),
            "beta_pace": ("pace", PPP_SHARED_CONTEXT_COLUMNS),
        }
        scalar_sites = {
            "offense_global_mean": "offense",
            "defense_global_mean": "defense",
            "pace_global_mean": "pace",
            "sigma_offense_season": "offense",
            "sigma_defense_season": "defense",
            "sigma_pace_season": "pace",
            "sigma_offense_team": "offense",
            "sigma_defense_team": "defense",
            "sigma_pace_team": "pace",
            "hca_team_mu": "home_advantage",
            "phi_score": "score",
        }
        game_sites = {
            "team1_ppp": ("team1_ppp", "ppp"),
            "team2_ppp": ("team2_ppp", "ppp"),
            "pace": ("pace", "pace"),
            "team1_score_mean": ("team1_score", "score"),
            "team2_score_mean": ("team2_score", "score"),
            "possessions_mean": ("possessions", "pace"),
        }
        missing_game_sites = sorted(game_sites.keys() - samples.keys())
        if missing_game_sites:
            raise RuntimeError(
                "The guide did not retain required deterministic game sites: "
                + ", ".join(missing_game_sites)
                + ". Refit with a guide that retains these sites."
            )
        required_sites = set(coefficient_sites) | set(scalar_sites) | {"hca_team"} | set(game_sites)
        for component in ("offense", "defense", "pace"):
            required_sites.update((f"{component}_season_rw", f"{component}_team_rw"))
        missing_sites = sorted(required_sites - samples.keys())
        if missing_sites:
            raise ValueError("Missing posterior parameter sites: " + ", ".join(missing_sites))
        n_draws = jnp.asarray(samples["phi_score"]).shape
        if len(n_draws) != 1 or n_draws[0] == 0:
            raise ValueError("phi_score must have shape (draws,) with at least one draw.")
        n_draws = n_draws[0]

        def checked_values(site: str, shape: tuple[int, ...]) -> Array:
            values = jnp.asarray(samples[site])
            expected = (n_draws, *shape)
            if values.shape != expected:
                raise ValueError(f"Posterior site {site!r} has shape {values.shape}; expected {expected}.")
            return values

        def summary_frame(
            values: Array,
            *,
            name: str,
            site: str,
            component: str,
            kind: str,
            labels: pl.DataFrame | None = None,
        ) -> pl.DataFrame:
            statistics = pl.DataFrame(summarize_samples(values).model_dump())
            if labels is not None:
                if labels.height != statistics.height:
                    raise ValueError(f"Label dimensions do not match posterior values for {name!r}.")
                statistics = labels.hstack(statistics)
            if "name" not in statistics.columns:
                statistics = statistics.with_columns(name=pl.lit(name))
            return statistics.with_columns(
                site=pl.lit(site),
                component=pl.lit(component),
                kind=pl.lit(kind),
            )

        season_labels = pl.DataFrame({"season": seasons}, schema={"season": pl.Int64})
        team_labels = pl.DataFrame({"team_id": team_ids}, schema={"team_id": pl.Int64})
        team_season_labels = team_labels.join(season_labels, how="cross")
        metadata_columns = ["ID", "season", "day_num", "date", "team1_id", "team1_name", "team2_id", "team2_name"]
        game_labels = fit_frame.select([column for column in metadata_columns if column in fit_frame.columns])
        if "ID" not in game_labels.columns:
            raise ValueError("The retained fitting frame must include ID to identify game summaries.")

        coefficients = []
        for site, component in scalar_sites.items():
            coefficients.append(
                summary_frame(
                    checked_values(site, ()),
                    name=site,
                    site=site,
                    component=component,
                    kind="global_parameter",
                )
            )
        for site, (component, columns) in coefficient_sites.items():
            labels = pl.DataFrame({"name": [f"{site}_{column}" for column in columns], "feature": columns})
            coefficients.append(
                summary_frame(
                    checked_values(site, (len(columns),)),
                    name=site,
                    site=site,
                    component=component,
                    kind="coefficient",
                    labels=labels,
                )
            )

        season_reports = []
        team_season_reports = []
        for component in ("offense", "defense", "pace"):
            season_site = f"{component}_season_rw"
            team_site = f"{component}_team_rw"
            season_walk = checked_values(season_site, (n_seasons,))
            team_walk = checked_values(team_site, (n_teams, n_seasons))
            # Center each draw exactly as model() does, including unknown teams
            # and padded seasons. Summarizing first would give wrong intervals.
            season_mean = (
                checked_values(f"{component}_global_mean", ())[:, None]
                + season_walk
                - season_walk.mean(axis=1, keepdims=True)
            )
            team_delta = team_walk - team_walk.mean(axis=1, keepdims=True)
            rating = season_mean[:, None, :] + team_delta
            for name, values, kind in (
                (season_site, season_walk, "raw"),
                (f"{component}_season_mean", season_mean, "combined"),
            ):
                season_reports.append(
                    summary_frame(
                        values,
                        name=name,
                        site=season_site,
                        component=component,
                        kind=kind,
                        labels=season_labels,
                    )
                )
            for name, values, kind in (
                (team_site, team_walk, "raw"),
                (f"{component}_team_delta", team_delta, "centered"),
                (f"{component}_rating", rating, "combined"),
            ):
                team_season_reports.append(
                    summary_frame(
                        values,
                        name=name,
                        site=team_site,
                        component=component,
                        kind=kind,
                        labels=team_season_labels,
                    )
                )

        team_report = summary_frame(
            checked_values("hca_team", (n_teams,)),
            name="hca_team",
            site="hca_team",
            component="home_advantage",
            kind="raw",
            labels=team_labels,
        )
        lookup = DataLoader(league=self.league).read(Files.teams)
        lookup_columns = {
            "TeamID": "team_id",
            "TeamName": "team_name",
            "FirstD1Season": "first_d1_season",
            "LastD1Season": "last_d1_season",
        }
        teams = lookup.select([column for column in lookup_columns if column in lookup.columns]).rename(
            lookup_columns, strict=False
        )
        if not {"team_id", "team_name"} <= set(teams.columns):
            raise ValueError("Team metadata must include TeamID and TeamName.")

        game_reports = []
        for site, (name, component) in game_sites.items():
            game_reports.append(
                summary_frame(
                    checked_values(site, (fit_frame.height,)),
                    name=name,
                    site=site,
                    component=component,
                    kind="expected_value",
                    labels=game_labels,
                )
            )
        for name, values in (
            ("spread", samples["team1_score_mean"] - samples["team2_score_mean"]),
            ("total", samples["team1_score_mean"] + samples["team2_score_mean"]),
        ):
            game_reports.append(
                summary_frame(
                    values,
                    name=name,
                    site="team1_score_mean,team2_score_mean",
                    component="score",
                    kind="expected_value",
                    labels=game_labels,
                )
            )
        for site in sorted(samples.keys() - required_sites):
            logger.warning("Unhandled posterior sample site: %s", site)

        return PointsPerPossessionInference(
            coef_frame=pl.concat(coefficients, how="diagonal_relaxed"),
            season_coef_frame=pl.concat(season_reports, how="vertical"),
            team_coef_frame=team_report.join(teams, on="team_id", how="left", validate="m:1"),
            season_team_coef_frame=pl.concat(team_season_reports, how="vertical").join(
                teams, on="team_id", how="left", validate="m:1"
            ),
            game_outputs_frame=pl.concat(game_reports, how="vertical"),
        )
