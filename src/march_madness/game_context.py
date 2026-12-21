"""Shared game features and pregame context for conditional tournament matchups."""

from bisect import bisect_left

import polars as pl

from march_madness.tournament_schedule import attach_tournament_schedule
from march_madness.types import League

LOCATION_COLUMNS = (
    "city",
    "state",
    "lat",
    "lng",
    "elevation",
)
FATIGUE_COLUMNS = (
    "b2b",
    "2in3",
    "3in4",
    "4in5",
)
EARTH_RADIUS_MILES = 3959.0


def haversine(
    lat1: str,
    lon1: str,
    lat2: str,
    lon2: str,
) -> pl.Expr:
    """Return great-circle distance in miles as a null-preserving expression."""
    a1, a2 = pl.col(lat1).radians(), pl.col(lat2).radians()
    delta = pl.col(lon2).radians() - pl.col(lon1).radians()
    a = (((a2 - a1) / 2).sin().pow(2) + a1.cos() * a2.cos() * (delta / 2).sin().pow(2)).clip(0, 1)
    return EARTH_RADIUS_MILES * 2 * pl.arctan2(a.sqrt(), (1 - a).sqrt())


def derive_hosting_context(frame: pl.DataFrame) -> pl.DataFrame:
    """Translate scheduled resident hosts into consistent home/away indicators.

    Parameters
    ----------
    frame : pl.DataFrame
        Games with team identifiers, hosting_status, and host_team_id.

    Returns
    -------
    pl.DataFrame
        Games with home, neutral, and H/A/N labels. Unknown hosting is neutral
        for modeling; hosting_status remains unknown for inspection.
    """
    return (
        frame.with_columns(hosting_status=pl.col("hosting_status").fill_null("unknown"))
        .with_columns(
            **{
                f"team{i}_home": (
                    (pl.col("hosting_status") == "host") & (pl.col("host_team_id") == pl.col(f"team{i}_id"))
                ).fill_null(value=False)
                for i in (1, 2)
            }
        )
        .with_columns(
            is_neutral=~(pl.col("team1_home") | pl.col("team2_home")),
            **{
                f"team{i}_loc": pl.when(pl.col(f"team{i}_home"))
                .then(pl.lit("H"))
                .when(pl.col(f"team{3 - i}_home"))
                .then(pl.lit("A"))
                .otherwise(pl.lit("N"))
                for i in (1, 2)
            },
        )
        .with_columns(loc=pl.col("team1_loc"))
    )


def derive_game_features(frame: pl.DataFrame) -> pl.DataFrame:
    """Calculate geographical and fatigue features from per-team inputs.

    Parameters
    ----------
    frame : pl.DataFrame
        Venue and team lat/lng/elevation columns, plus per-team b2b, 2in3,
        3in4, and 4in5 indicators. Measurements may be null.

    Returns
    -------
    pl.DataFrame
        Input with travel, elevation change, relative/shared fatigue, and
        signed-log differences. Missing inputs propagate to derived features.
    """
    frame = frame.with_columns(
        **{f"team{i}_travel_distance": haversine(f"team{i}_lat", f"team{i}_lng", "lat", "lng") for i in (1, 2)},
        **{f"team{i}_elevation_change": pl.col("elevation") - pl.col(f"team{i}_elevation") for i in (1, 2)},
    ).with_columns(
        **{
            f"{name}_diff": pl.col(f"team1_{name}") - pl.col(f"team2_{name}")
            for name in ("travel_distance", "elevation_change", *FATIGUE_COLUMNS)
        },
        **{f"{name}_total": pl.col(f"team1_{name}") + pl.col(f"team2_{name}") for name in FATIGUE_COLUMNS},
    )
    frame = frame.with_columns(
        **{f"{name}_diff_abs": pl.col(f"{name}_diff").abs() for name in FATIGUE_COLUMNS},
        **{
            f"log_{name}_diff": pl.col(f"{name}_diff").sign() * pl.col(f"{name}_diff").abs().log1p()
            for name in ("travel_distance", "elevation_change")
        },
        fatigue_score_diff=pl.sum_horizontal([pl.col(f"{name}_diff") for name in FATIGUE_COLUMNS], ignore_nulls=False),
    )
    return frame.with_columns(
        **{
            f"fatigue_effect_{i}": pl.sum_horizontal(
                [pl.col(f"{name}_diff") for name in FATIGUE_COLUMNS[:i]], ignore_nulls=False
            )
            for i in range(1, 5)
        }
    )


def _prediction_rest(
    frame: pl.DataFrame,
    *,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
    schedule_frame: pl.DataFrame,
    historical_games_frame: pl.DataFrame,
) -> pl.DataFrame:
    # Only non-NCAA observations contribute actual dates
    # A hypothetical team's tournament history comes from its bracket path, never actual advancement.
    history: dict[tuple[int, int], list[int]] = {}
    for team in (1, 2):
        for season, team_id, day in (
            historical_games_frame.filter(~pl.col("is_ncaa_tourney").fill_null(value=False).cast(pl.Boolean))
            .select("season", f"team{team}_id", "day_num")
            .iter_rows()
        ):
            if season is not None and team_id is not None and day is not None:
                history.setdefault((season, team_id), []).append(day)
    for days in history.values():
        days.sort()
    seed_map = {(year, team): seed for year, team, seed in seeds_frame.select("Season", "TeamID", "Seed").iter_rows()}
    parents = {}
    for year, slot, strong, weak in slots_frame.select("Season", "Slot", "StrongSeed", "WeakSeed").iter_rows():
        parents[year, strong] = slot
        parents[year, weak] = slot
    bounds = {
        (year, slot): (early, late)
        for year, slot, early, late in schedule_frame.select(
            "season", "slot", "early_day_num", "late_day_num"
        ).iter_rows()
    }
    cache = {}

    def indicators(year, team, target):
        key = year, team, target
        if key in cache:
            return cache[key]
        unknown = (None,) * 4
        early, late = bounds.get((year, target), (None, None))
        if early is None or late is None or early > late or (year, team) not in history:
            return unknown
        days = history[year, team]
        intervals = [(day, day) for day in days[: bisect_left(days, early)]]
        # An observed non-NCAA game inside the possible target window also makes
        # ordering ambiguous; it cannot safely be treated as a previous game.
        if bisect_left(days, late + 1) != bisect_left(days, early):
            return unknown
        ref = seed_map.get((year, team))
        visited = set()
        while ref is not None and ref != target:
            if ref in visited:
                return unknown
            visited.add(ref)
            parent = parents.get((year, ref))
            if parent == target:
                break
            low, high = bounds.get((year, parent), (None, None))
            if low is None or high is None or low > high or high >= early:
                return unknown
            intervals.append((low, high))
            ref = parent
        else:
            return unknown
        lows = sorted(low for low, _ in intervals)
        highs = sorted(high for _, high in intervals)
        result = []
        for count, window in ((1, 1), (1, 2), (2, 3), (3, 4)):
            if len(intervals) < count:
                result.append(0)
                continue
            shortest, longest = early - highs[-count], late - lows[-count]
            result.append(1 if longest <= window else 0 if shortest > window else None)
        cache[key] = tuple(result)
        return cache[key]

    values = [
        (*indicators(year, team1, slot), *indicators(year, team2, slot))
        for year, team1, team2, slot in frame.select("season", "team1_id", "team2_id", "tourney_slot").iter_rows()
    ]
    names = [f"team{i}_{name}" for i in (1, 2) for name in FATIGUE_COLUMNS]
    rest_frame = pl.DataFrame(values, schema=dict.fromkeys(names, pl.Int8), orient="row")
    return frame.with_columns(rest_frame.get_columns())


def derive_prediction_context(
    matchups_frame: pl.DataFrame,
    *,
    league: League,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
    schedule_frame: pl.DataFrame,
    team_locations_frame: pl.DataFrame,
    cities_frame: pl.DataFrame,
    seasons_frame: pl.DataFrame,
    historical_games_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Build tournament prediction context without using actual advancement.

    Parameters
    ----------
    matchups_frame : pl.DataFrame
        Matchups with season, team1_id, and team2_id. Context columns are
        replaced; unrelated data, row order, duplicates, and orientation remain.
    league : League
        League used to select schedule records.
    seeds_frame, slots_frame, schedule_frame : pl.DataFrame
        Kaggle seeds/slots and the generated multi-league tournament schedule.
    team_locations_frame : pl.DataFrame
        Home locations keyed by season/team_id with city, state, lat, lng,
        and elevation, as returned by derive_team_locations.
    cities_frame : pl.DataFrame
        Geocoded venues keyed by city_id.
    seasons_frame : pl.DataFrame
        Kaggle seasons containing Season and DayZero.
    historical_games_frame : pl.DataFrame
        Observed games with season, team identifiers, day_num, and
        is_ncaa_tourney. Actual NCAA advancement is not used for rest.

    Returns
    -------
    pl.DataFrame
        Pregame context and features. Unknown hosting is neutral, unavailable
        geography/rest is null, minutes is 40, and unresolved days default to
        137. day_num_defaulted distinguishes estimated from scheduled dates.
    """
    schedule_frame = schedule_frame.filter(pl.col("league") == league)
    frame = attach_tournament_schedule(
        matchups_frame,
        league=league,
        seeds_frame=seeds_frame,
        slots_frame=slots_frame,
        schedule_frame=schedule_frame,
    )
    frame = derive_hosting_context(frame).with_columns(
        day_num_defaulted=~(
            pl.col("early_day_num").is_not_null() & (pl.col("early_day_num") == pl.col("late_day_num"))
        ).fill_null(value=False),
        day_num=pl.when(pl.col("early_day_num") == pl.col("late_day_num"))
        .then(pl.col("early_day_num"))
        .otherwise(pl.lit(137)),
        minutes=pl.lit(40),
        is_ncaa_tourney=pl.lit(value=True),
        is_conf_tourney=pl.lit(value=False),
        is_secondary_tourney=pl.lit(value=False),
    )
    reference_frame = seasons_frame.select(
        season=pl.col("Season"),
        day_zero=pl.col("DayZero").str.to_date("%m/%d/%Y"),
    )
    frame = (
        frame.drop("day_zero", "date", strict=False)
        .join(
            reference_frame,
            on="season",
            how="left",
            validate="m:1",
            maintain_order="left",
        )
        .with_columns(
            day_num_sq=pl.col("day_num").pow(2),
            date=pl.col("day_zero") + pl.duration(days=pl.col("day_num")),
        )
    )
    for i in (1, 2):
        names = [f"team{i}_{name}" for name in LOCATION_COLUMNS]
        frame = frame.drop(names, strict=False).join(
            team_locations_frame.select("season", "team_id", *LOCATION_COLUMNS).rename(
                {"team_id": f"team{i}_id", **{name: f"team{i}_{name}" for name in LOCATION_COLUMNS}}
            ),
            on=["season", f"team{i}_id"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    frame = frame.drop(LOCATION_COLUMNS, strict=False).join(
        cities_frame.select("city_id", *LOCATION_COLUMNS),
        on="city_id",
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    # A known resident host can supply missing venue coordinates
    # However, unknown hosting must never turn a team's home city into an invented venue.
    frame = frame.with_columns(
        **{
            name: pl.coalesce(
                pl.col(name),
                pl.when(pl.col("team1_home")).then(pl.col(f"team1_{name}")),
                pl.when(pl.col("team2_home")).then(pl.col(f"team2_{name}")),
            )
            for name in LOCATION_COLUMNS
        }
    )
    frame = _prediction_rest(
        frame,
        seeds_frame=seeds_frame,
        slots_frame=slots_frame,
        schedule_frame=schedule_frame,
        historical_games_frame=historical_games_frame,
    )
    frame = derive_game_features(frame)
    return frame.select(
        *matchups_frame.columns, *[name for name in frame.columns if name not in matchups_frame.columns]
    )


def apply_tournament_hosting(
    frame: pl.DataFrame,
    *,
    league: League,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
    schedule_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Apply reconstructed hosting only to historical NCAA tournament games.

    Parameters
    ----------
    frame : pl.DataFrame
        Historical games with is_ncaa_tourney and existing location indicators.
    league : League
        League whose schedule should be used.
    seeds_frame, slots_frame, schedule_frame : pl.DataFrame
        Bracket and generated schedule references.

    Returns
    -------
    pl.DataFrame
        Games in original order with tournament location indicators replaced
        and schedule metadata added. Observed dates, sites, minutes, and rest
        are retained. Non-NCAA location indicators are unchanged.
    """
    from march_madness.tournament_schedule import attach_tournament_schedule

    row_name = "_context_row"
    while row_name in frame.columns:
        row_name += "_"
    frame = frame.with_row_index(row_name)
    tournament_frame = frame.filter(pl.col("is_ncaa_tourney")).select(row_name, "season", "team1_id", "team2_id")
    tournament_frame = derive_hosting_context(
        attach_tournament_schedule(
            tournament_frame,
            league=league,
            seeds_frame=seeds_frame,
            slots_frame=slots_frame,
            schedule_frame=schedule_frame,
        )
    )
    # Historical city_id is an observed site, not a schedule override.
    tournament_frame = tournament_frame.drop("season", "team1_id", "team2_id", "city_id")
    if "loc" not in frame.columns:
        tournament_frame = tournament_frame.drop("loc")
    overlap = set(tournament_frame.columns) & set(frame.columns) - {row_name}
    joined_frame = frame.join(
        tournament_frame.rename({name: f"{row_name}_{name}" for name in overlap}),
        on=row_name,
        how="left",
        validate="1:1",
        maintain_order="left",
    )
    return joined_frame.with_columns(
        **{
            name: pl.when(pl.col("is_ncaa_tourney")).then(pl.col(f"{row_name}_{name}")).otherwise(pl.col(name))
            for name in overlap
        }
    ).drop(row_name, *[f"{row_name}_{name}" for name in overlap])
