"""Command-line interface for March Madness models."""

from datetime import date

from cyclopts import App

from march_madness.bracket import run_bracket
from march_madness.elo import run_elo
from march_madness.geocoding import run_geocode
from march_madness.odds import run_odds
from march_madness.predict import run_predict
from march_madness.tournament_schedule import run_tournament_schedule
from march_madness.tune import run_tune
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
    *,
    league: League = "M",
    seed: int = 42,
    n_trials: int = 100,
    start_season: int = 2010,
    study_name: str | None = None,
    load_if_exists: bool = True,
    show_plots: bool = True,
) -> None:
    run_tune(
        league=league,
        seed=seed,
        n_trials=n_trials,
        start_season=start_season,
        study_name=study_name,
        load_if_exists=load_if_exists,
        show_plots=show_plots,
    )


@app.command
def bracket(
    *,
    season: int | None = None,
    league: League = "M",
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
    *,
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
    *,
    league: League = "M",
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


@app.command
def tournament_schedule(
    *,
    league: League | None = None,
    season: int | None = None,
) -> None:
    """Build NCAA tournament dates, sites, and hosting assignments."""
    run_tournament_schedule(
        league=league,
        season=season,
    )
