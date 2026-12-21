"""Resolve tournament brackets and attach schedule data without file access."""

from functools import cache

import polars as pl

from march_madness.types import League

KEY = [
    "league",
    "season",
    "slot",
]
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
