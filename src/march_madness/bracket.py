"""Bracket generation script."""

from march_madness.loader import DataLoader
from march_madness.types import League


def run_bracket(
    league: League,
    season: int | None,
    *,
    save: bool = True,
) -> None:
    """Run the bracket generation for the given league and season."""
    data_constructor = DataLoader(league=league)
    data_constructor.create_bracket(season=season, save=save)
