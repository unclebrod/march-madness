"""Build NCAA tournament schedules from historical data and published assignments.

The supplemental CSV is maintained separately in data/. It contains partial
records keyed by league, season, and slot; compatible records may cite different
sources. Rebuilding never uses NCAA tournament H/A/N labels to infer hosts.
"""

import logging
from functools import cache
from pathlib import Path

import polars as pl

from march_madness.loader import DataLoader, Files
from march_madness.settings import DATA_DIR
from march_madness.types import League

logger = logging.getLogger(__name__)

KEY = [
    "league",
    "season",
    "slot",
]
SUPPLEMENT_NAME = f"{Files.ncaa_tourney_schedule_supplement.name}.csv"
OUTPUT_NAME = f"{Files.ncaa_tourney_schedule.name}.csv"
SUPPLEMENT_SCHEMA = {
    "league": pl.String,
    "season": pl.Int64,
    "slot": pl.String,
    "early_day_num": pl.Int64,
    "late_day_num": pl.Int64,
    "city_id": pl.Int64,
    "host_team_id": pl.Int64,
    "hosting_status": pl.String,
    "source_url": pl.String,
    "source_published_date": pl.String,
}
OUTPUT_SCHEMA = {
    **{k: SUPPLEMENT_SCHEMA[k] for k in KEY},
    "round": pl.Int64,
    **{k: SUPPLEMENT_SCHEMA[k] for k in ("early_day_num", "late_day_num", "city_id", "host_team_id", "hosting_status")},
    **{
        f"{field}_{suffix}": pl.String
        for field in ("date", "city", "hosting")
        for suffix in ("source", "source_published_date")
    },
}
NEUTRAL_SOURCE = "https://www.kaggle.com/competitions/march-machine-learning-mania-2026/data"
WOMEN_NEUTRAL_SOURCE = (
    "https://ncaanewsarchive.s3.amazonaws.com/sa/"
    "2015-02-11_di-women-s-basketball-committee-provides-early-look-at-upcoming-championship-selections.html"
)
WOMEN_2021_SOURCE = (
    "https://www.ncaa.org/news/2021/2/19/game-times-and-broadcast-information-announced-for-2021-"
    "ncaa-division-i-women-s-basketball-championship.aspx"
)


def resolve_bracket(
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return scheduled slots and unordered team-pair mappings without using results.

    Parameters
    ----------
    seeds_frame, slots_frame : pl.DataFrame
        One season of Kaggle seeds and slot definitions, with original columns.

    Returns
    -------
    tuple[pl.DataFrame, pl.DataFrame]
        Slot/round rows and team_low/team_high/slot rows for possible matchups.

    Raises
    ------
    ValueError
        If seeds, slots, references, or bracket branches are inconsistent.
    """
    if seeds_frame["Seed"].n_unique() != seeds_frame.height or seeds_frame["TeamID"].n_unique() != seeds_frame.height:
        raise ValueError("Duplicate seeds or teams in bracket.")
    if slots_frame["Slot"].n_unique() != slots_frame.height:
        raise ValueError("Duplicate bracket slots.")
    teams = dict(seeds_frame.select("Seed", "TeamID").iter_rows())
    branches = {slot: (a, b) for slot, a, b in slots_frame.select("Slot", "StrongSeed", "WeakSeed").iter_rows()}
    if teams.keys() & branches.keys():
        raise ValueError("Seed and slot identifiers overlap.")
    active = set()

    @cache
    def descendants(ref: str) -> frozenset[int]:
        if ref in teams:
            return frozenset([teams[ref]])
        if ref not in branches or ref in active:
            raise ValueError(f"Missing or cyclic bracket reference: {ref}")
        active.add(ref)
        left, right = (descendants(x) for x in branches[ref])
        active.remove(ref)
        if left & right:
            raise ValueError(f"Overlapping bracket branches at {ref}.")
        return left | right

    pairs = {}
    for slot, (left, right) in branches.items():
        for a in descendants(left):
            for b in descendants(right):
                pair = tuple(sorted((a, b)))
                if pair in pairs:
                    raise ValueError(f"Ambiguous meeting slot for {pair}.")
                pairs[pair] = slot
    roots = branches.keys() - {ref for refs in branches.values() for ref in refs}
    if len(roots) != 1 or descendants(next(iter(roots))) != frozenset(teams.values()):
        raise ValueError("Bracket must have one root containing every seeded team.")
    schedule_frame = slots_frame.select(pl.col("Slot").alias("slot")).with_columns(
        pl.col("slot").str.extract(r"^R([1-6])", 1).cast(pl.Int64).fill_null(0).alias("round")
    )
    pair_frame = pl.DataFrame(
        [(a, b, slot) for (a, b), slot in pairs.items()],
        schema={"team_low": pl.Int64, "team_high": pl.Int64, "slot": pl.String},
        orient="row",
    )
    return schedule_frame, pair_frame


def resolve_tournament_matchups(
    matchups_frame: pl.DataFrame,
    *,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Attach full seeds and conditional tournament meeting slots to matchups.

    Parameters
    ----------
    matchups_frame : pl.DataFrame
        One league's matchups containing season, team1_id, and team2_id.
        Existing columns, team ordering, row ordering, and duplicates are retained.
    seeds_frame : pl.DataFrame
        Kaggle seeds with Season, Seed, and TeamID; may span multiple seasons.
    slots_frame : pl.DataFrame
        Kaggle slots with Season, Slot, StrongSeed, and WeakSeed.

    Returns
    -------
    pl.DataFrame
        Input with `team1_seed`, `team2_seed`, `tourney_slot`, and `tourney_round` added.
        Round zero identifies First Four games. Available individual seeds are
        retained; missing identifiers, unseeded teams, absent seed seasons, and
        self-matchups have null meeting metadata. No outcomes or schedule files
        are used to determine the conditional meeting slot.

    Raises
    ------
    ValueError
        If required columns are missing, output names already exist, or a
        relevant seeded season has missing or invalid bracket definitions.
    """
    output_schema = {
        "team1_seed": pl.String,
        "team2_seed": pl.String,
        "tourney_slot": pl.String,
        "tourney_round": pl.Int64,
    }
    for name, frame, required in (
        ("matchups_frame", matchups_frame, {"season", "team1_id", "team2_id"}),
        ("seeds_frame", seeds_frame, {"Season", "Seed", "TeamID"}),
        ("slots_frame", slots_frame, {"Season", "Slot", "StrongSeed", "WeakSeed"}),
    ):
        if missing := required - set(frame.columns):
            raise ValueError(f"{name} is missing required columns: {sorted(missing)}")
    if collisions := set(output_schema) & set(matchups_frame.columns):
        raise ValueError(f"Matchups already contain output columns: {sorted(collisions)}")
    if matchups_frame.is_empty():
        return matchups_frame.with_columns(**{name: pl.lit(None, dtype=dtype) for name, dtype in output_schema.items()})

    # Work on a narrow frame so temporary names cannot collide with caller data.
    working_frame = matchups_frame.select(pl.col("season", "team1_id", "team2_id").cast(pl.Int64))
    seed_frames: list[pl.DataFrame] = []
    pair_frames: list[pl.DataFrame] = []
    for year in working_frame["season"].drop_nulls().unique().sort():
        year_seeds_frame = seeds_frame.filter(pl.col("Season") == year).select("Seed", "TeamID")
        if year_seeds_frame.is_empty():
            continue
        year_slots_frame = slots_frame.filter(pl.col("Season") == year).select("Slot", "StrongSeed", "WeakSeed")
        if year_slots_frame.is_empty():
            raise ValueError(f"Seeded season {year} has no slot definitions.")
        if any(year_seeds_frame.null_count().row(0)) or any(year_slots_frame.null_count().row(0)):
            raise ValueError(f"Null seed or slot definitions for season {year}.")
        try:
            schedule_frame, pair_frame = resolve_bracket(
                seeds_frame=year_seeds_frame,
                slots_frame=year_slots_frame,
            )
        except ValueError as error:
            raise ValueError(f"Invalid bracket for season {year}: {error}") from error
        seed_frames.append(
            year_seeds_frame.select(
                season=pl.lit(year, dtype=pl.Int64),
                TeamID=pl.col("TeamID").cast(pl.Int64),
                Seed=pl.col("Seed").cast(pl.String),
            )
        )
        pair_frames.append(
            pair_frame.join(schedule_frame, on="slot", validate="m:1").select(
                season=pl.lit(year, dtype=pl.Int64),
                team_low=pl.col("team_low"),
                team_high=pl.col("team_high"),
                tourney_slot=pl.col("slot"),
                tourney_round=pl.col("round"),
            )
        )
    if not seed_frames:
        return matchups_frame.with_columns(**{name: pl.lit(None, dtype=dtype) for name, dtype in output_schema.items()})

    seed_lookup_frame = pl.concat(seed_frames)
    for team in ("team1", "team2"):
        working_frame = working_frame.join(
            seed_lookup_frame.rename({"TeamID": f"{team}_id", "Seed": f"{team}_seed"}),
            on=["season", f"{team}_id"],
            how="left",
            validate="m:1",
            maintain_order="left",
        )
    # Horizontal min/max otherwise ignore nulls, potentially making a partial pair.
    complete_pair = pl.col("team1_id").is_not_null() & pl.col("team2_id").is_not_null()
    working_frame = working_frame.with_columns(
        team_low=pl.when(complete_pair).then(pl.min_horizontal("team1_id", "team2_id")),
        team_high=pl.when(complete_pair).then(pl.max_horizontal("team1_id", "team2_id")),
    ).join(
        pl.concat(pair_frames),
        on=["season", "team_low", "team_high"],
        how="left",
        validate="m:1",
        maintain_order="left",
    )
    return matchups_frame.with_columns(working_frame.select(*output_schema).get_columns())


def attach_tournament_schedule(
    matchups_frame: pl.DataFrame,
    *,
    league: League,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
    schedule_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Resolve meeting slots and attach one league's schedule, preserving rows.

    Parameters
    ----------
    matchups_frame : pl.DataFrame
        Matchups containing season, team1_id, and team2_id. Existing schedule
        and resolution columns are replaced, making repeated calls safe.
    league : League
        League used to select schedule records.
    seeds_frame, slots_frame, schedule_frame : pl.DataFrame
        Kaggle bracket references and the generated tournament schedule.

    Returns
    -------
    pl.DataFrame
        Matchups with seed, slot, round, schedule bounds, site, and provenance.
    """
    schedule_frame = schedule_frame.cast(OUTPUT_SCHEMA).filter(pl.col("league") == league).drop("league")
    schedule_frame = schedule_frame.rename({"slot": "tourney_slot", "round": "tourney_round"})
    owned = set(schedule_frame.columns) - {"season", "tourney_slot", "tourney_round"}
    owned.update({"team1_seed", "team2_seed", "tourney_slot", "tourney_round"})
    matchups_frame = matchups_frame.drop(owned & set(matchups_frame.columns))
    resolved_frame = resolve_tournament_matchups(matchups_frame, seeds_frame=seeds_frame, slots_frame=slots_frame)
    return resolved_frame.join(
        schedule_frame.drop("tourney_round"),
        on=["season", "tourney_slot"],
        how="left",
        validate="m:1",
        maintain_order="left",
    )


def derive_womens_tournament_hosting(
    schedule_frame: pl.DataFrame,
    *,
    seeds_frame: pl.DataFrame,
    slots_frame: pl.DataFrame,
    regular_season_frame: pl.DataFrame,
    game_cities_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Infer women's opening-round hosts from conservative home-city evidence.

    Parameters
    ----------
    schedule_frame : pl.DataFrame
        Schedule records with the generated output schema. Existing assignments
        are retained. Only unknown women's rounds 0–2 from 2010 onward qualify.
    seeds_frame, slots_frame : pl.DataFrame
        Women's Kaggle seeds and slot definitions, including Season columns.
    regular_season_frame : pl.DataFrame
        Women's compact regular-season results. Identified home games establish
        seasonal city evidence; NCAA tournament location labels are never used.
    game_cities_frame : pl.DataFrame
        Women's Kaggle game cities. Only Regular records contribute evidence.

    Returns
    -------
    pl.DataFrame
        Schedule with qualifying hosting fields filled, preserving rows, order,
        and all other columns. Ambiguous cases remain unknown for verification.

    Notes
    -----
    A qualifying city is a tied modal home city supported by games on at least
    two dates. A pod needs one city and one participating candidate, with no
    competing school having qualifying evidence in that city. From 2015 onward
    the inferred host must be the pod's sole seed on lines 1–4. The 2021 neutral
    exception is preserved. Verified supplemental assignments are merged later.
    """
    eligible_frame = schedule_frame.filter(
        (pl.col("league") == "W")
        & (pl.col("season") >= 2010)
        & (pl.col("season") != 2021)
        & pl.col("round").is_between(0, 2)
    )
    if eligible_frame.is_empty():
        return schedule_frame.clone()
    home_frame = (
        regular_season_frame.filter(pl.col("DayNum") <= 132)
        .join(
            game_cities_frame.filter(pl.col("CRType") == "Regular").select(
                "Season", "DayNum", "WTeamID", "LTeamID", "CityID"
            ),
            on=["Season", "DayNum", "WTeamID", "LTeamID"],
            how="inner",
            validate="1:1",
        )
        .select(
            "Season",
            "DayNum",
            "CityID",
            TeamID=pl.when(pl.col("WLoc") == "H")
            .then(pl.col("WTeamID"))
            .when(pl.col("WLoc") == "A")
            .then(pl.col("LTeamID")),
        )
        .drop_nulls()
        .group_by("Season", "TeamID", "CityID")
        .agg(pl.col("DayNum").n_unique().alias("home_dates"))
        .filter(
            (pl.col("home_dates") >= 2) & (pl.col("home_dates") == pl.col("home_dates").max().over("Season", "TeamID"))
        )
    )
    home_cities = {
        (year, team): set(frame["CityID"]) for (year, team), frame in home_frame.group_by("Season", "TeamID")
    }
    city_teams = {(year, city): set(frame["TeamID"]) for (year, city), frame in home_frame.group_by("Season", "CityID")}
    assignments = {}
    reasons = {}
    for (year,), year_schedule_frame in eligible_frame.group_by("season"):
        year_seeds_frame = seeds_frame.filter(pl.col("Season") == year)
        year_slots_frame = slots_frame.filter(pl.col("Season") == year)
        if year_seeds_frame.is_empty() or year_slots_frame.is_empty():
            continue
        seed_map = dict(year_seeds_frame.select("Seed", "TeamID").iter_rows())
        branches = {
            slot: (left, right)
            for slot, left, right in year_slots_frame.select("Slot", "StrongSeed", "WeakSeed").iter_rows()
        }
        parents = {child: slot for slot, children in branches.items() for child in children}
        # Reuse the existing graph validation before following parent links.
        resolve_bracket(year_seeds_frame, year_slots_frame)

        def pod_for(ref, parents=parents):
            while not ref.startswith("R2"):
                ref = parents[ref]
            return ref

        pod_teams = {}
        for seed, team in seed_map.items():
            pod_teams.setdefault(pod_for(seed), set()).add(team)
        schedule_rows = year_schedule_frame.to_dicts()
        pod_rows = {}
        for row in schedule_rows:
            pod_rows.setdefault(pod_for(row["slot"]), []).append(row)
        top_seeds = {team for seed, team in seed_map.items() if int(seed[1:3]) <= 4}
        for pod, rows in pod_rows.items():
            cities = {row["city_id"] for row in rows if row["city_id"] is not None}
            reason = None
            if len(cities) != 1:
                reason = "missing_or_conflicting_city"
            else:
                city = next(iter(cities))
                candidates = {team for team in pod_teams[pod] if city in home_cities.get((year, team), set())}
                if len(candidates) != 1:
                    reason = "no_unique_participating_candidate"
                else:
                    host = next(iter(candidates))
                    if city_teams.get((year, city), set()) != {host}:
                        reason = "shared_home_city"
                    elif year >= 2015 and pod_teams[pod] & top_seeds != {host}:
                        reason = "replacement_host_requires_verification"
            if reason is not None:
                reasons[reason] = reasons.get(reason, 0) + 1
                logger.debug("Women's hosting unresolved for %s %s: %s", year, pod, reason)
                continue
            for row in rows:
                if row["hosting_status"] == "unknown" and row["city_id"] == city:
                    assignments[(year, row["slot"])] = host
    rows = schedule_frame.to_dicts()
    for row in rows:
        if row["league"] == "W" and (host := assignments.get((row["season"], row["slot"]))) is not None:
            row.update(
                host_team_id=host,
                hosting_status="host",
                hosting_source="inferred:WRegularSeasonCompactResults.csv+WGameCities.csv:modal-home-city-v1",
                hosting_source_published_date=None,
            )
    logger.info("Inferred %s women's hosting assignments; unresolved pod reasons: %s", len(assignments), reasons)
    return pl.DataFrame(rows, schema=schedule_frame.schema)


def _read_supplement(loader: DataLoader) -> pl.DataFrame:
    try:
        frame = loader.read(Files.ncaa_tourney_schedule_supplement)
    except FileNotFoundError:
        return pl.DataFrame(schema=SUPPLEMENT_SCHEMA)
    if set(frame.columns) != set(SUPPLEMENT_SCHEMA):
        raise ValueError(f"{SUPPLEMENT_NAME} must contain columns {list(SUPPLEMENT_SCHEMA)}")
    return frame.cast(SUPPLEMENT_SCHEMA)


def _validate_assignments(
    frame: pl.DataFrame,
    cities: set[int],
    teams: dict[str, set[int]],
) -> None:
    for row in frame.iter_rows(named=True):
        if row["league"] not in teams or any(row[k] is None for k in KEY):
            raise ValueError(f"Invalid schedule key: {row}")
        early, late = row["early_day_num"], row["late_day_num"]
        if (early is None) != (late is None) or (early is not None and early > late):
            raise ValueError(f"Invalid date bounds for {tuple(row[k] for k in KEY)}")
        if row["city_id"] is not None and row["city_id"] not in cities:
            raise ValueError(f"Unknown CityID: {row['city_id']}")
        status, host = row["hosting_status"], row["host_team_id"]
        if status not in (None, "unknown", "neutral", "host"):
            raise ValueError(f"Invalid hosting_status: {status}")
        if (host is not None) != (status == "host"):
            raise ValueError("host_team_id must be supplied exactly when hosting_status is host.")
        if host is not None and host not in teams[row["league"]]:
            raise ValueError(f"Unknown host team: {host}")
        if "source_url" in row:
            if not row["source_url"] or not row["source_published_date"]:
                raise ValueError("Supplemental records require a source URL and publication date.")
    if "source_published_date" in frame.columns:
        frame.select(pl.col("source_published_date").str.to_date("%Y-%m-%d", strict=True))


def merge_assignments(
    base_frame: pl.DataFrame,
    supplement_frame: pl.DataFrame,
) -> pl.DataFrame:
    """Fill missing observations with compatible, field-specific supplemental records.

    Observed dates and cities win conflicts. Hosting is independent of source
    H/A/N labels. Conflicting supplemental values raise ValueError.
    """
    records = {tuple(row[k] for k in KEY): row for row in base_frame.iter_rows(named=True)}
    fields = {
        "date": ("early_day_num", "late_day_num"),
        "city": ("city_id",),
        "hosting": ("host_team_id", "hosting_status"),
    }
    assignments = {}
    for row in supplement_frame.sort([*KEY, "source_published_date", "source_url"]).iter_rows(named=True):
        key = tuple(row[k] for k in KEY)
        if key not in records:
            raise ValueError(f"Supplement references a slot without a seeded bracket: {key}")
        for field, columns in fields.items():
            value = tuple(row[c] for c in columns)
            if field == "hosting":
                if row["hosting_status"] in (None, "unknown"):
                    continue
            elif all(v is None for v in value):
                continue
            assignment_key = (key, field)
            if assignment_key in assignments and assignments[assignment_key][0] != value:
                raise ValueError(f"Conflicting supplemental {field} assignments for {key}")
            assignments.setdefault(assignment_key, (value, row["source_url"], row["source_published_date"]))
    for (key, field), (value, source, published) in assignments.items():
        row = records[key]
        columns = fields[field]
        existing = tuple(row[c] for c in columns)
        if field != "hosting" and row[f"{field}_source"] is not None:
            disagrees = existing != value
            if field == "date":
                disagrees = not (value[0] <= existing[0] <= existing[1] <= value[1])
            if disagrees:
                logger.warning(
                    "Observed %s supersedes supplemental assignment for %s: %s versus %s", field, key, existing, value
                )
            continue
        row.update(zip(columns, value, strict=True))
        row[f"{field}_source"] = source
        row[f"{field}_source_published_date"] = published
    return pl.DataFrame(list(records.values()), schema=OUTPUT_SCHEMA)


def build_tournament_schedule(
    *,
    data_dir: Path = DATA_DIR,
    league: League | None = None,
    season: int | None = None,
) -> pl.DataFrame:
    """Build selected tournament schedules from local CSVs without writing files.

    Parameters
    ----------
    data_dir : Path
        Directory containing Kaggle files and the optional supplemental CSV.
    league : {"M", "W"} or None
        League to build; None builds both.
    season : int or None
        Season to build; None builds all seeded seasons.

    Returns
    -------
    pl.DataFrame
        Unique league/season/slot records with field-specific provenance.
    """
    if league not in (None, "M", "W"):
        raise ValueError("league must be M, W, or None.")
    loaders = {team_league: DataLoader(league=team_league, data_dir=data_dir) for team_league in ("M", "W")}
    supplement = _read_supplement(loaders["M"])
    city_ids = set(loaders["M"].read(Files.cities)["CityID"])
    team_ids = {team_league: set(loader.read(Files.teams)["TeamID"]) for team_league, loader in loaders.items()}
    _validate_assignments(supplement, city_ids, team_ids)
    frames = []
    for selected in [league] if league else ["M", "W"]:
        loader = loaders[selected]
        seeds = loader.read(Files.ncaa_tourney_seeds)
        slots = loader.read(Files.ncaa_tourney_slots)
        results = loader.read(Files.ncaa_tourney_compact_results)
        game_cities = loader.read(Files.game_cities).filter(pl.col("CRType") == "NCAA")
        if season is not None:
            seeds = seeds.filter(pl.col("Season") == season)
            slots = slots.filter(pl.col("Season") == season)
        for missing in set(slots["Season"]) - set(seeds["Season"]):
            logger.info("Skipping %s %s: no tournament seeds.", selected, missing)
        for (year,), year_seeds in seeds.group_by("Season", maintain_order=True):
            base, pairs = resolve_bracket(year_seeds, slots.filter(pl.col("Season") == year))
            games = (
                results.filter(pl.col("Season") == year)
                .with_columns(
                    pl.min_horizontal("WTeamID", "LTeamID").alias("team_low"),
                    pl.max_horizontal("WTeamID", "LTeamID").alias("team_high"),
                )
                .join(pairs, on=["team_low", "team_high"], how="left", validate="m:1")
            )
            if games["slot"].null_count() or games["slot"].n_unique() != games.height:
                raise ValueError(f"Historical games do not map uniquely: {selected} {year}")
            games = games.join(
                game_cities.select("Season", "DayNum", "WTeamID", "LTeamID", "CityID"),
                on=["Season", "DayNum", "WTeamID", "LTeamID"],
                how="left",
                validate="1:1",
            )
            observations = {r["slot"]: r for r in games.iter_rows(named=True)}
            rows = []
            for item in base.iter_rows(named=True):
                row = dict.fromkeys(OUTPUT_SCHEMA)
                row.update(item, league=selected, season=year, hosting_status="unknown")
                obs = observations.get(item["slot"])
                if obs is not None:
                    row.update(
                        early_day_num=obs["DayNum"],
                        late_day_num=obs["DayNum"],
                        date_source=f"{selected}NCAATourneyCompactResults.csv",
                    )
                    if obs["CityID"] is not None:
                        row.update(city_id=obs["CityID"], city_source=f"{selected}GameCities.csv")
                if selected == "M":
                    row.update(hosting_status="neutral", hosting_source=NEUTRAL_SOURCE)
                elif year == 2021:
                    row.update(
                        hosting_status="neutral",
                        hosting_source=WOMEN_2021_SOURCE,
                        hosting_source_published_date="2021-02-19",
                    )
                elif year >= 2015 and item["round"] >= 3:
                    row.update(
                        hosting_status="neutral",
                        hosting_source=WOMEN_NEUTRAL_SOURCE,
                        hosting_source_published_date="2015-02-11",
                    )
                rows.append(row)
            frames.append(pl.DataFrame(rows, schema=OUTPUT_SCHEMA))
            logger.info("Mapped %s %s: %s played games, %s bracket slots.", selected, year, games.height, base.height)
    base = pl.concat(frames) if frames else pl.DataFrame(schema=OUTPUT_SCHEMA)
    if league in (None, "W"):
        women_loader = loaders["W"]
        base = derive_womens_tournament_hosting(
            base,
            seeds_frame=women_loader.read(Files.ncaa_tourney_seeds),
            slots_frame=women_loader.read(Files.ncaa_tourney_slots),
            regular_season_frame=women_loader.read(Files.regular_season_compact_results),
            game_cities_frame=women_loader.read(Files.game_cities),
        )
    selected_supplement = supplement
    if league is not None:
        selected_supplement = selected_supplement.filter(pl.col("league") == league)
    if season is not None:
        selected_supplement = selected_supplement.filter(pl.col("season") == season)
    output = merge_assignments(base, selected_supplement)
    _validate_assignments(output, city_ids, team_ids)
    if output.select(KEY).n_unique() != output.height:
        raise ValueError("Duplicate generated schedule keys.")
    return output.sort("league", "season", "round", "slot")


def run_tournament_schedule(
    *,
    league: League | None = None,
    season: int | None = None,
) -> None:
    """Generate the local tournament schedule, preserving unselected output rows.

    Parameters
    ----------
    league : {"M", "W"} or None
        League to rebuild; defaults to both.
    season : int or None
        Season to rebuild; defaults to all seeded seasons.
    """
    output = build_tournament_schedule(league=league, season=season)
    path = DATA_DIR / OUTPUT_NAME
    if league is not None or season is not None:
        try:
            previous = DataLoader(data_dir=DATA_DIR).read(Files.ncaa_tourney_schedule).cast(OUTPUT_SCHEMA)
        except FileNotFoundError:
            previous = pl.DataFrame(schema=OUTPUT_SCHEMA)
        selected = pl.lit(value=True)
        if league is not None:
            selected &= pl.col("league") == league
        if season is not None:
            selected &= pl.col("season") == season
        output = pl.concat([previous.filter(~selected), output]).sort("league", "season", "round", "slot")
    output.write_csv(path)
    logger.info(
        "Wrote %s rows to %s; %s missing dates, %s missing cities, %s unknown hosting.",
        output.height,
        path,
        output["early_day_num"].null_count(),
        output["city_id"].null_count(),
        output.filter(pl.col("hosting_status") == "unknown").height,
    )
