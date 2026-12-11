"""Command-line interface for March Madness models."""

from datetime import date

from cyclopts import App

from march_madness.bracket import run_bracket
from march_madness.elo import run_elo
from march_madness.geocoding import run_geocode
from march_madness.loader import DataLoader
from march_madness.odds import run_odds
from march_madness.predict import run_predict
from march_madness.tuner import Tuner
from march_madness.types import EspnLeague, League

app = App()


@app.command
def predict(
    *,
    seed: int = 42,
    num_samples: int = 2_000,
    num_steps: int = 25_000,
    suffix: str = "",
    use_best_params: bool = True,
    progress_bar: bool = True,
    save: bool = True,
) -> None:
    run_predict(
        seed=seed,
        num_samples=num_samples,
        num_steps=num_steps,
        suffix=suffix,
        use_best_params=use_best_params,
        progress_bar=progress_bar,
        save=save,
    )


@app.command
def tune(
    league: League = "M",
    model: str = "ppp",
    inference: str = "svi",
    num_samples: int = 1_000,
    # mcmc_params: McmcParams | None = None,
    # svi_params: SviParams | None = None,
    n_trials: int = 50,
) -> None:
    data_constructor = DataLoader(league=league)
    df = data_constructor.load_game_team_box_scores()
    trainer_cls = TRAINER_MAP[model]
    tuner = Tuner(
        df=df,
        trainer_cls=trainer_cls,
        league=league,
    )
    tuner.tune(
        inference=inference,
        num_samples=num_samples,
        n_trials=n_trials,
        # mcmc_params=mcmc_params,
        # svi_params=svi_params,
    )


@app.command
def bracket(
    season: int | None = None,
    league: League = "M",
    *,
    save: bool = True,
) -> None:
    # TODO: clean this up later
    run_bracket(
        league=league,
        season=season,
        save=save,
    )


@app.command
def geocode() -> None:
    run_geocode()


@app.command
def odds(
    league: EspnLeague = "mens-college-basketball",
    start_date: date = date(year=2026, month=3, day=19),
    end_date: date = date(year=2026, month=3, day=20),
) -> None:
    run_odds(
        league=league,
        start_date=start_date,
        end_date=end_date,
    )


@app.command
def elo(
    league: League = "M",
    *,
    tune: bool = True,
    n_trials: int = 100,
    starting_rating: int = 0,
    scale_factor: float = 400,
    denominator_baseline: float = 7.5,
    k_factor: float = 32,
    season_carryover: float = 0.880909198124617,
    hca: float = 0.4791259918853443,
    decay: float = 0.8770430595292348,
    shift: float = 5.011022004050616,
    advantage_scale: float = 0.00032279515387965106,
    max_upset_boost: float = 3.745746081635934,
) -> None:
    run_elo(
        league=league,
        tune=tune,
        n_trials=n_trials,
        starting_rating=starting_rating,
        scale_factor=scale_factor,
        season_carryover=season_carryover,
        hca=hca,
        decay=decay,
        shift=shift,
        denominator_baseline=denominator_baseline,
        k_factor=k_factor,
        advantage_scale=advantage_scale,
        max_upset_boost=max_upset_boost,
    )
