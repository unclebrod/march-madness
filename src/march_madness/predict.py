"""Prediction runner for March Madness models."""

import logging

import polars as pl

from march_madness.loader import DataLoader
from march_madness.models.ppp_model import PointsPerPossessionTrainer
from march_madness.settings import OUTPUT_DIR

logger = logging.getLogger(__name__)


def run_predict(
    *,
    seed: int = 42,
    num_samples: int = 2_000,
    num_steps: int = 25_000,
    suffix: str = "",
    use_best_params: bool = True,
    progress_bar: bool = True,
    save: bool = True,
) -> None:
    """Run predictions for the specified league."""
    logger.info("Starting predictions for March Madness models...")

    pred_frame_list: list[pl.DataFrame] = []

    for league in ["M", "W"]:
        logger.info("Processing league: %s", league)

        data_constructor = DataLoader(league=league)
        train_frame = data_constructor.load_game_box_scores()
        test_frame = data_constructor.load_prediction_context(
            data_constructor.load_test_data(),
            historical_games_frame=train_frame,
        )

        trainer = PointsPerPossessionTrainer(
            league=league,
            use_best_params=use_best_params,
            seed=seed,
        )
        trainer.fit(
            frame=train_frame,
            num_samples=num_samples,
            num_steps=num_steps,
            progress_bar=progress_bar,
        )
        inference = trainer.infer()

        if save:
            inference.save(trainer.path)

        pred_frame = trainer.predict(frame=test_frame)
        pred_frame_list.append(pred_frame)

        if save:
            pred_frame.write_csv(trainer.path / "preds.csv")

        logger.info("Finished training for league: %s", league)

    submission_frame = pl.concat(pred_frame_list, how="vertical_relaxed")

    if save:
        submission_suffix = f"_{suffix}" if suffix else ""

        # This format is the "regular" format for the Kaggle competition
        submission_frame.select(
            pl.col("ID"),
            pl.col("team1_win_prob_mean").alias("Pred"),
        ).write_csv(OUTPUT_DIR / f"final_submission{submission_suffix}.csv")

        # This format is for the alternative competition using the spread as the prediction
        submission_frame.select(
            pl.col("ID"),
            (pl.col("spread_mean") * -1).alias("Pred"),
        ).write_csv(OUTPUT_DIR / f"final_submission_spread{submission_suffix}.csv")
