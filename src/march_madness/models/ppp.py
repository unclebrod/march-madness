"""Points per possession probabilistic model."""

import logging
from dataclasses import dataclass
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpyro
import numpyro.distributions as dist
import polars as pl
from jax.nn import softplus
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from march_madness.encoder import LabelEncoder, SequentialEncoder
from march_madness.loader import Files
from march_madness.models.numpyro_model import NumpyroModel
from march_madness.settings import OUTPUT_DIR
from march_madness.trainer import Trainer
from march_madness.utils import summarize_samples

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
    "team1_coach",
    "team2_coach",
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


def fill_missing_coaches(frame: pl.DataFrame) -> pl.DataFrame:
    """Provide a fitting category for missing coach names."""
    coach_columns = [
        "team1_coach",
        "team2_coach",
    ]
    return frame.with_columns(
        *(pl.col(col).fill_null("__MISSING_COACH__") for col in coach_columns if col in frame.columns)
    )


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
    coach_pipeline = Pipeline(
        [
            (
                "fill_missing_coaches",
                FunctionTransformer(
                    fill_missing_coaches,
                    validate=False,
                    feature_names_out="one-to-one",
                ),
            ),
            ("encode", LabelEncoder()),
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
            ("coaches", coach_pipeline, ["team1_coach", "team2_coach"]),
        ],
        remainder="passthrough",
        verbose_feature_names_out=False,
    ).set_output(transform="polars")


@dataclass
class PointsPerPossessionData:
    context_shared: jnp.ndarray  # fixed effects, directionally invariant
    context_relative: jnp.ndarray  # fixed effects, relative to team1 vs team2

    n_teams: int | None  # number of unique teams
    n_seasons: int | None  # number of unique seasons
    n_coaches: int | None  # number of unique coaches

    season: jnp.ndarray  # season encoding
    team1: jnp.ndarray  # team1 encoding
    team2: jnp.ndarray  # team2 encoding
    team1_coach: jnp.ndarray  # team1 coach encoding
    team2_coach: jnp.ndarray  # team2 coach encoding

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
    # coach_coef_df: pl.DataFrame
    game_outputs_df: pl.DataFrame

    def save(self, path: str = "M") -> None:
        self.coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/coefs.csv")
        self.season_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/season_coefs.csv")
        self.team_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/team_coefs.csv")
        self.season_team_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/season_team_coefs.csv")
        # self.coach_coef_df.write_csv(OUTPUT_DIR / f"{path}/ppp/coach_coefs.csv")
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
        coach_std: float = 0.01,
        hca_team_mu_mean: float = 0.02,
        hca_team_mu_std: float = 0.01,
        hca_team_std: float = 0.02,
        phi_score_rate: float = 0.05,
        **kwargs,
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

        # ---- Coach effects ----
        # with numpyro.plate("coaches", data.n_coaches):
        #     coach = numpyro.sample("coach", dist.Normal(0, coach_std))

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

        # ---- Coach effects ----
        # team1_coach = coach[data.team1_coach]
        # team2_coach = coach[data.team2_coach]

        # ---- Expected points per possession for each team ----
        team1_ppp = softplus(
            team1_offense
            - team2_defense
            # + team1_coach
            # - team2_coach
            + fixed_effects_ppp_shared
            + fixed_effects_ppp_relative
            + (hca_team[data.team1] * data.team1_home)
        )
        team2_ppp = softplus(
            team2_offense
            - team1_defense
            # + team2_coach
            # - team1_coach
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
        numpyro.deterministic("spread", team2_score - team1_score)
        numpyro.deterministic("total", team1_score + team2_score)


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
        feature_frame = self.pipeline.fit_transform(observation_frame).select(PPP_FEATURE_COLUMNS)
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
        predict_frame = self.pipeline.transform(frame)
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
        team1_score = samples["team1_score"]
        team2_score = samples["team2_score"]
        team1_win_prob = (team1_score > team2_score).mean(axis=0)
        team2_win_prob = (team2_score > team1_score).mean(axis=0)
        team1_win_prob_adj = team1_win_prob / (team1_win_prob + team2_win_prob)
        team2_win_prob_adj = team2_win_prob / (team1_win_prob + team2_win_prob)
        return predict_frame.select(*[x for x in select_columns if x in predict_frame.columns]).with_columns(
            team1_win_prob=pl.Series(team1_win_prob_adj.tolist()),
            team2_win_prob=pl.Series(team2_win_prob_adj.tolist()),
            team1_score=pl.Series(team1_score.mean(axis=0).tolist()),
            team2_score=pl.Series(team2_score.mean(axis=0).tolist()),
            team1_ppp=pl.Series(samples["team1_ppp"].mean(axis=0).tolist()),
            team2_ppp=pl.Series(samples["team2_ppp"].mean(axis=0).tolist()),
            pace=pl.Series(samples["pace"].mean(axis=0).tolist()),
            possessions=pl.Series(samples["possessions"].mean(axis=0).tolist()),
            spread=pl.Series(samples["spread"].mean(axis=0).tolist()),
            total=pl.Series(samples["total"].mean(axis=0).tolist()),
        )

    def generate_data(
        self,
        feature_frame: pl.DataFrame,
        *,
        observation_frame: pl.DataFrame | None = None,
    ) -> PointsPerPossessionData:
        team_encoder = self.pipeline.named_transformers_["teams"]
        season_encoder = self.pipeline.named_transformers_["season"]
        coach_encoder = self.pipeline.named_transformers_["coaches"].named_steps["encode"]

        return PointsPerPossessionData(
            context_shared=feature_frame.select(PPP_SHARED_CONTEXT_COLUMNS).to_jax(),
            context_relative=feature_frame.select(PPP_RELATIVE_CONTEXT_COLUMNS).to_jax(),
            n_teams=len(team_encoder.classes_),
            n_seasons=len(season_encoder.classes_),
            n_coaches=len(coach_encoder.classes_),
            season=feature_frame["season"].to_jax(),
            team1=feature_frame["team1_id"].to_jax(),
            team2=feature_frame["team2_id"].to_jax(),
            team1_coach=feature_frame["team1_coach"].to_jax(),
            team2_coach=feature_frame["team2_coach"].to_jax(),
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
        # coach_list: list[pl.DataFrame] = []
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

            # if k in ["coach"]:
            #     df = pl.DataFrame(summary_dict).with_columns(
            #         name=pl.lit(k),
            #         coach_name=pl.Series(self.preprocessors["coach_encoder"].classes_),
            #     )
            #     coach_list.append(df)
            #     continue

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
            # coach_coef_df=pl.concat(coach_list),
            game_outputs_df=pl.concat(game_list),
        )
        if save:
            inference.save(path=self.league)
        return inference
