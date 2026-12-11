"""Points per possession probabilistic model."""

import logging
from dataclasses import dataclass
from typing import Any, ClassVar

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import polars as pl
from jax.nn import softplus
from optuna.trial import BaseTrial
from pydantic import BaseModel
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from march_madness.encoder import LabelEncoder, SequentialEncoder
from march_madness.loader import Files
from march_madness.models.numpyro_model import NumpyroModel
from march_madness.settings import OUTPUT_DIR
from march_madness.trainer import Trainer

logger = logging.getLogger(__name__)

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
    "days_into_season_norm",
    "days_into_season_norm_sq",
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
    "days_into_season_norm",
    "days_into_season_norm_sq",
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

# Inputs shared by training and prediction; observations, recency weights,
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
        "alpha": trial.suggest_float("alpha", 0.0, 1.0),
        "beta_ppp_shared_std": trial.suggest_float("beta_ppp_std", 0.01, 0.5),
        "beta_ppp_relative_std": trial.suggest_float("beta_ppp_std", 0.01, 0.5),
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


def make_ppp_pipeline(*, season_padding: int = 1) -> Pipeline:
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
    mean: list[float] | list[list[float]]
    std: list[float] | list[list[float]]
    percentile_025: list[float] | list[list[float]]
    percentile_500: list[float] | list[list[float]]
    percentile_975: list[float] | list[list[float]]

    def get_index(self, index: int) -> "SummaryStats":
        """Get summary statistics for a specific index."""
        return SummaryStats(
            mean=self.mean[index],
            std=self.std[index],
            percentile_025=self.percentile_025[index],
            percentile_500=self.percentile_500[index],
            percentile_975=self.percentile_975[index],
        )


def summarize_samples(site_samples: dict[str, Any]) -> SummaryStats:
    """Generates summary statistics for the samples for 0/1-dimensional sites."""
    if np.ndim(site_samples) == 1:
        site_samples = site_samples.reshape(-1, 1)  # Ensure arr is 2D for quantile calculation
    return SummaryStats(
        mean=np.mean(site_samples, axis=0).tolist(),
        std=np.std(site_samples, axis=0).tolist(),
        percentile_025=np.percentile(site_samples, 2.5, axis=0).tolist(),
        percentile_500=np.percentile(site_samples, 50, axis=0).tolist(),
        percentile_975=np.percentile(site_samples, 97.5, axis=0).tolist(),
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

    recency_weight: jnp.ndarray | None = None  # optional weight for each game based on within-season recency


@dataclass
class PointsPerPossessionInference:
    coef_df: pl.DataFrame
    season_coef_df: pl.DataFrame
    team_coef_df: pl.DataFrame
    season_team_coef_df: pl.DataFrame
    game_outputs_df: pl.DataFrame

    def save(self, path: str = "M") -> None:
        self.coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/coefs.csv")
        self.season_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/season_coefs.csv")
        self.team_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/team_coefs.csv")
        self.season_team_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/season_team_coefs.csv")
        self.game_outputs_df.write_csv(OUTPUT_DIR / f"{path}/ppp/game_outputs.csv")


class PointsPerPossessionModel(NumpyroModel):
    name = "ppp"

    def model(
        self,
        data: PointsPerPossessionData,
        alpha: float = 1.0,  # recency weighting parameter; higher values correspond to more weight on recent games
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
    ) -> None:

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

        # ---- Recency weighting ----
        if data.recency_weight is not None:
            scale = jnp.exp(alpha * data.recency_weight)
        else:
            scale = jnp.ones(n_games)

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

    def __init__(self, seed: int = 42, **kwargs) -> None:
        self.model = PointsPerPossessionModel()
        self.seed = seed
        super().__init__(pipeline=make_ppp_pipeline(), **kwargs)

    def fit(
        self,
        frame: pl.DataFrame,
        **kwargs,
    ) -> None:
        observation_frame = filter_ppp_frame(frame)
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
        if bool(jnp.any(non_tie_prob == 0)):
            raise ValueError("Cannot estimate win probabilities: all predictive score draws are tied for a game.")

        def summarize(name, draws, mean_draws=None) -> list[pl.Series]:
            """Summarize paired draws, optionally using conditional means."""
            mean = (draws if mean_draws is None else mean_draws).mean(axis=0)
            lower, median, upper = jnp.quantile(draws, jnp.array([0.025, 0.5, 0.975]), axis=0)
            return [
                pl.Series(f"{name}_{suffix}", values.tolist())
                for suffix, values in (("mean", mean), ("median", median), ("0025", lower), ("0975", upper))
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
            recency_weight=observation_frame["recency_weight"].to_jax() if observation_frame is not None else None,
        )

    def infer(self, *, save: bool = True, **kwargs) -> PointsPerPossessionInference:
        """Run inference on the trained model."""
        coef_list: list[pl.DataFrame] = []
        season_list: list[pl.DataFrame] = []
        team_list: list[pl.DataFrame] = []
        season_team_list: list[pl.DataFrame] = []
        game_list: list[pl.DataFrame] = []

        season_classes = self.preprocessors["season_encoder"].classes_
        team_classes = self.preprocessors["team_encoder"].classes_

        teams_select = [
            pl.col("TeamID").alias("team_id"),
            pl.col("TeamName").alias("team_name"),
        ]
        if self.league == "M":
            teams_select += [
                pl.col("FirstD1Season").alias("first_d1_season"),
                pl.col("LastD1Season").alias("last_d1_season"),
            ]
        teams = self.data_loader.read(Files.teams).select(teams_select)

        for k, v in self.model.samples.items():
            summary = summarize_samples(v)
            if k in [
                "defense_team_rw",
                "offense_team_rw",
                "pace_team_rw",
            ]:
                for team_idx, team in enumerate(team_classes):
                    df = pl.DataFrame(summary.get_index(team_idx).model_dump()).with_columns(
                        team_id=pl.lit(team),
                        season=pl.Series(season_classes),
                        name=pl.lit(k),
                    )
                    season_team_list.append(df)
                continue

            summary_dict = summary.model_dump()

            if k in [
                "defense_season_rw",
                "offense_season_rw",
                "pace_season_rw",
                "hca_season",
            ]:
                df = pl.DataFrame(summary_dict).with_columns(
                    name=pl.lit(k),
                    season=pl.Series(season_classes),
                )
                season_list.append(df)
                continue

            if k in ["hca_team"]:
                df = pl.DataFrame(summary_dict).with_columns(
                    name=pl.lit(k),
                    team_id=pl.Series(team_classes),
                )
                team_list.append(df)
                continue

            if k in [
                "team1_ppp",
                "team2_ppp",
                "pace",
                "spread",
                "total",
                "team1_win_prob",
                "team2_win_prob",
            ]:
                df = pl.DataFrame(summary_dict).with_columns(
                    name=pl.lit(k),
                )
                game_list.append(df)
                continue

            if any(x in k for x in ["sigma", "phi", "global_mean", "hca_team_mu"]):
                df = pl.DataFrame(summary_dict).with_columns(name=pl.lit(k))
            elif "beta" in k:
                df = pl.DataFrame(summary_dict).with_columns(
                    name=pl.Series([f"{k}_{x}" for x in CONTEXT_INDICATOR_COLUMNS + CONTEXT_NUMERIC_COLUMNS]),
                )
            else:
                logger.warning(f"Unhandled posterior sample key: {k}")
                continue

            coef_list.append(df)

        inference = PointsPerPossessionInference(
            coef_df=pl.concat(coef_list),
            season_coef_df=pl.concat(season_list),
            team_coef_df=pl.concat(team_list).join(teams, on="team_id", how="left"),
            season_team_coef_df=pl.concat(season_team_list, how="vertical_relaxed").join(
                teams, on="team_id", how="left"
            ),
            game_outputs_df=pl.concat(game_list),
        )
        if save:
            inference.save(path=self.league)
        return inference
