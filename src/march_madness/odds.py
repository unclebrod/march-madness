"""Extract odds data from ESPN's API and save to CSV."""

import logging
from datetime import date, timedelta
from typing import Any, TypedDict

import polars as pl
import requests

from march_madness.settings import OUTPUT_DIR
from march_madness.types import EspnLeague

logger = logging.getLogger(__name__)


class Odds(TypedDict):
    provider_name: str
    details: str
    total: float
    spread: float
    home_team: str
    away_team: str
    home_moneyline: float
    away_moneyline: float
    home_spread_line: float
    home_spread_odds: float
    away_spread_line: float
    away_spread_odds: float
    total_over_odds: float
    total_under_odds: float


def extract_odds(odds: dict[str, Any]) -> Odds:
    return Odds(
        provider_name=odds.get("provider", {}).get("name"),
        details=odds.get("details"),
        total=odds.get("overUnder"),
        spread=odds.get("spread"),
        home_team=odds.get("homeTeamOdds", {}).get("team", {}).get("displayName"),
        away_team=odds.get("awayTeamOdds", {}).get("team", {}).get("displayName"),
        home_moneyline=odds.get("moneyline", {}).get("home", {}).get("close", {}).get("odds"),
        away_moneyline=odds.get("moneyline", {}).get("away", {}).get("close", {}).get("odds"),
        home_spread_line=odds.get("pointSpread", {}).get("home", {}).get("close", {}).get("line"),
        home_spread_odds=odds.get("pointSpread", {}).get("home", {}).get("close", {}).get("odds"),
        away_spread_line=odds.get("pointSpread", {}).get("away", {}).get("close", {}).get("line"),
        away_spread_odds=odds.get("pointSpread", {}).get("away", {}).get("close", {}).get("odds"),
        total_over_odds=odds.get("total", {}).get("over", {}).get("close", {}).get("odds"),
        total_under_odds=odds.get("total", {}).get("under", {}).get("close", {}).get("odds"),
    )


def _breakeven_probs_expr(col: pl.Expr) -> pl.Expr:
    return pl.when(col > 0).then(100 / (col + 100)).otherwise(-col / (-col + 100))


def run_odds(
    *,
    league: EspnLeague = "mens-college-basketball",
    start_date: date = date(year=2026, month=3, day=19),
    end_date: date = date(year=2026, month=3, day=20),
):
    if league == "mens-college-basketball":
        league_str = "M"
    elif league == "womens-college-basketball":
        league_str = "W"
    else:
        raise ValueError(f"Unsupported league: {league}")

    odds_list: list[Odds] = []
    url = f"https://site.api.espn.com/apis/site/v2/sports/basketball/{league}/scoreboard"
    # Get all dates between start and end (inclusive) and format them as YYYYMMDD
    dates_list = [(start_date + timedelta(days=i)).strftime("%Y%m%d") for i in range((end_date - start_date).days + 1)]
    for dates in dates_list:
        logger.info("Fetching odds for date: %s", dates)
        response = requests.get(url, params={"dates": dates})
        data = response.json()
        for event in data.get("events", []):
            for competition in event.get("competitions", []):
                for odds in competition.get("odds", []):
                    odds_list.append(extract_odds(odds))

    if odds_list:
        frame = (
            pl.DataFrame(odds_list)
            .with_columns(
                home_breakeven_prob=_breakeven_probs_expr(
                    pl.col("home_moneyline").str.replace("+", "", literal=True).cast(pl.Float64)
                ),
                away_breakeven_prob=_breakeven_probs_expr(
                    pl.col("away_moneyline").str.replace("+", "", literal=True).cast(pl.Float64)
                ),
            )
            .with_columns(
                home_win_prob=pl.col("home_breakeven_prob")
                / (pl.col("home_breakeven_prob") + pl.col("away_breakeven_prob")),
                away_win_prob=pl.col("away_breakeven_prob")
                / (pl.col("home_breakeven_prob") + pl.col("away_breakeven_prob")),
            )
        )

        frame.write_csv(OUTPUT_DIR / f"{league_str}/espn_odds.csv")
