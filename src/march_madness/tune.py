"""Tuning class for model hyperparameters."""

import json
import logging
from collections.abc import Generator
from dataclasses import dataclass
from pathlib import Path

import optuna
import optuna.visualization as vis
import polars as pl
from optuna.samplers import TPESampler
from sklearn.metrics import root_mean_squared_error

from march_madness.loader import DataLoader
from march_madness.models.ppp_model import PPP_BEST_PARAMS_STUDY_NAME, PointsPerPossessionTrainer, get_ppp_optuna_params
from march_madness.settings import OUTPUT_DIR
from march_madness.types import League

logger = logging.getLogger(__name__)


@dataclass(kw_only=True, slots=True, frozen=True)
class TrainTestSplit:
    train: pl.DataFrame
    test: pl.DataFrame
    season: int


def run_tune(
    *,
    league: League,
    seed: int,
    n_trials: int,
    start_season: int = 2012,
    study_name: str | None = None,
    load_if_exists: bool = True,
    show_plots: bool = True,
) -> None:
    """Function to run the tuning process."""
    if study_name is None:
        study_name = f"ppp_{league}_{PPP_BEST_PARAMS_STUDY_NAME}"
        logger.info("No study name provided; using %s", study_name)

    study_dir = OUTPUT_DIR / league / "ppp" / study_name
    study_dir.mkdir(parents=True, exist_ok=True)

    data_loader = DataLoader(league=league)
    frame = data_loader.load_game_box_scores()
    # Context is independent of trial parameters; build it once for all folds.
    prediction_context_frame = data_loader.load_prediction_context(
        frame.filter(pl.col("is_ncaa_tourney")),
        historical_games_frame=frame,
    )

    study = optuna.create_study(
        direction="minimize",
        study_name=study_name,
        sampler=TPESampler(seed=seed),
        storage="sqlite:///data/optuna.sqlite3",
        load_if_exists=load_if_exists,
    )
    study.optimize(
        lambda trial: objective(
            trial,
            seed=seed,
            league=league,
            frame=frame,
            start_season=start_season,
            prediction_context_frame=prediction_context_frame,
        ),
        n_trials=n_trials,
        n_jobs=1,
    )

    best_trial = study.best_trial
    best_params = dict(best_trial.params)

    with Path(study_dir / "best_params.json").open("w", encoding="utf-8") as f:
        json.dump(best_params, f, indent=4)

    season_results = pl.DataFrame(
        [
            {
                "trial": trial.number,
                "season": int(key.removeprefix("season_")),
                **result,
            }
            for trial in study.trials
            for key, result in trial.user_attrs.items()
            if key.startswith("season_")
        ]
    )
    season_results.write_csv(study_dir / "season_results.csv")

    if show_plots:
        # Objective value over successive trials
        vis.plot_optimization_history(study).show()

        # Estimated importance of each hyperparameter
        vis.plot_param_importances(study).show()

        # Objective value vs. individual hyperparameters
        vis.plot_slice(study).show()

        # Empirical distribution function of a study
        vis.plot_edf(study).show()

    logger.info("Study complete.")


def generate_train_test_data(
    frame: pl.DataFrame,
    *,
    start_season: int = 2010,
) -> Generator[TrainTestSplit]:
    """Generate training and validation data for tuning."""
    max_season = frame["season"].max()
    for season in range(start_season, max_season + 1):
        logger.info(f"Tuning for season {season}.")
        train_frame = frame.filter(
            pl.col("season")
            .lt(season)
            .or_(
                pl.col("season")
                .eq(season)
                .and_(pl.col("is_ncaa_tourney").eq(0).and_(pl.col("is_secondary_tourney").eq(0)))
            ),
        )
        test_frame = frame.filter(
            pl.col("season").eq(season),
            pl.col("is_ncaa_tourney").eq(1),
        )
        if train_frame.is_empty() or test_frame.is_empty():
            logger.info("Empty train or test dataframe, skipping this fold.")
            continue
        yield TrainTestSplit(
            train=train_frame,
            test=test_frame,
            season=season,
        )


def objective(
    trial: optuna.Trial,
    seed: int,
    league: League,
    frame: pl.DataFrame,
    start_season: int = 2012,
    prediction_context_frame: pl.DataFrame | None = None,
) -> float:

    params = get_ppp_optuna_params(trial)
    if prediction_context_frame is None:
        prediction_context_frame = DataLoader(league=league).load_prediction_context(
            frame.filter(pl.col("is_ncaa_tourney")),
            historical_games_frame=frame,
        )

    team1_score_true: list[float] = []
    team2_score_true: list[float] = []

    team1_score_pred: list[float] = []
    team2_score_pred: list[float] = []

    for train_test_split in generate_train_test_data(frame=frame, start_season=start_season):
        trainer = PointsPerPossessionTrainer(
            league=league,
            seed=seed,
            params=params,
        )
        trainer.fit(
            frame=train_test_split.train,
        )
        test_frame = train_test_split.test
        fold_context_frame = prediction_context_frame.filter(pl.col("season") == train_test_split.season)
        pred_frame = trainer.predict(frame=fold_context_frame)

        # Accumulate actual scores and predicted scores for evaluation
        team1_score_true.extend(test_frame["team1_score"].to_list())
        team2_score_true.extend(test_frame["team2_score"].to_list())

        team1_score_pred.extend(pred_frame["team1_score_mean"].to_list())
        team2_score_pred.extend(pred_frame["team2_score_mean"].to_list())

        # Also keep track of the RMSE for each season individually
        season_rmse = float(
            root_mean_squared_error(
                y_true=(test_frame["team1_score"].to_list() + test_frame["team2_score"].to_list()),
                y_pred=(pred_frame["team1_score_mean"].to_list() + pred_frame["team2_score_mean"].to_list()),
            )
        )
        trial.set_user_attr(
            f"season_{train_test_split.season}",
            {
                "score_rmse": season_rmse,
                "n_games": test_frame.height,
            },
        )

    # Pool both teams so each score contributes equally, regardless of team labels.
    return root_mean_squared_error(
        y_true=team1_score_true + team2_score_true,
        y_pred=team1_score_pred + team2_score_pred,
    )
