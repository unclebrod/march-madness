"""Focused tests for bracket reconstruction and schedule precedence."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import polars as pl

from march_madness.settings import DATA_DIR
from march_madness.tournament_schedule import (
    OUTPUT_NAME,
    OUTPUT_SCHEMA,
    SUPPLEMENT_NAME,
    SUPPLEMENT_SCHEMA,
    _validate_assignments,
    build_tournament_schedule,
    derive_womens_tournament_hosting,
    merge_assignments,
    resolve_bracket,
    resolve_tournament_matchups,
    run_tournament_schedule,
)


class BracketTests(unittest.TestCase):
    def setUp(self):
        self.seeds = pl.DataFrame({"Seed": ["W01", "W16a", "W16b", "W08", "W09"], "TeamID": [1, 2, 3, 4, 5]})
        self.slots = pl.DataFrame(
            {
                "Slot": ["W16", "R1W1", "R1W8", "R2W1"],
                "StrongSeed": ["W16a", "W01", "W08", "R1W1"],
                "WeakSeed": ["W16b", "W16", "W09", "R1W8"],
            }
        )

    def test_conditional_first_four_and_later_pairings(self):
        schedule, pairs = resolve_bracket(self.seeds, self.slots)
        mapping = {(a, b): slot for a, b, slot in pairs.iter_rows()}
        self.assertEqual(mapping[2, 3], "W16")
        self.assertEqual(mapping[1, 2], "R1W1")
        self.assertEqual(mapping[1, 3], "R1W1")
        self.assertEqual(mapping[3, 5], "R2W1")
        self.assertEqual(schedule.filter(pl.col("slot") == "W16")["round"].item(), 0)
        self.assertEqual(pairs.height, 10)
        reversed_pairs = resolve_bracket(self.seeds.reverse(), self.slots.reverse())[1]
        self.assertEqual(
            pairs.sort("team_low", "team_high").to_dicts(), reversed_pairs.sort("team_low", "team_high").to_dicts()
        )

    def test_invalid_graphs_fail(self):
        for frame in [
            self.slots.with_columns(
                pl.when(pl.col("Slot") == "W16").then(pl.lit("missing")).otherwise(pl.col("WeakSeed")).alias("WeakSeed")
            ),
            self.slots.with_columns(
                pl.when(pl.col("Slot") == "W16").then(pl.lit("R2W1")).otherwise(pl.col("WeakSeed")).alias("WeakSeed")
            ),
            pl.concat([self.slots, self.slots.head(1)]),
        ]:
            with self.assertRaises(ValueError):
                resolve_bracket(self.seeds, frame)


class MatchupTests(unittest.TestCase):
    def setUp(self):
        fixture = BracketTests()
        fixture.setUp()
        self.seeds_frame = fixture.seeds.with_columns(Season=pl.lit(2025))
        self.slots_frame = fixture.slots.with_columns(Season=pl.lit(2025))

    def resolve(self, frame, **kwargs):
        return resolve_tournament_matchups(
            frame,
            seeds_frame=kwargs.get("seeds_frame", self.seeds_frame),
            slots_frame=kwargs.get("slots_frame", self.slots_frame),
        )

    def test_first_four_swapping_and_preserved_input(self):
        frame = pl.DataFrame(
            {
                "season": [2025] * 7,
                "team1_id": [2, 1, 3, 3, 1, 1, 5],
                "team2_id": [3, 2, 1, 5, 4, 4, 3],
                "team_low": [99] * 7,
                "slot": ["caller metadata"] * 7,
                "ID": [9, 8, 7, 6, 5, 5, 4],
            }
        ).with_columns(pl.col("season", "team1_id", "team2_id").cast(pl.Int32))
        result = self.resolve(frame)
        self.assertTrue(result.select(frame.columns).equals(frame))
        self.assertEqual(result["tourney_slot"].to_list(), ["W16", "R1W1", "R1W1", "R2W1", "R2W1", "R2W1", "R2W1"])
        self.assertEqual(result["tourney_round"].to_list(), [0, 1, 1, 2, 2, 2, 2])
        self.assertEqual(result["team1_seed"].to_list(), ["W16a", "W01", "W16b", "W16b", "W01", "W01", "W09"])
        self.assertEqual(result["team2_seed"].to_list(), ["W16b", "W16a", "W01", "W09", "W08", "W08", "W16b"])

    def test_missing_ids_unseeded_teams_absent_seasons_and_self_matchups(self):
        frame = pl.DataFrame(
            {
                "season": [2025, 2025, 2025, 2025, 2020, None],
                "team1_id": [1, None, 1, 1, 1, 1],
                "team2_id": [999, 2, None, 1, 2, 2],
            }
        )
        result = self.resolve(frame)
        self.assertEqual(result["team1_seed"].to_list(), ["W01", None, "W01", "W01", None, None])
        self.assertEqual(result["team2_seed"].to_list(), [None, "W16a", None, "W01", None, None])
        self.assertEqual(result["tourney_slot"].null_count(), frame.height)
        self.assertEqual(result["tourney_round"].null_count(), frame.height)
        no_seeds = self.resolve(frame.with_columns(season=pl.lit(2020)))
        self.assertEqual(no_seeds["team1_seed"].null_count(), frame.height)

    def test_multiple_seasons_and_only_relevant_brackets(self):
        other_seeds = self.seeds_frame.with_columns(Season=pl.lit(2026), TeamID=pl.col("TeamID") + 10)
        other_slots = self.slots_frame.with_columns(Season=pl.lit(2026))
        # Irrelevant malformed data must not affect requested seasons.
        irrelevant_seeds = self.seeds_frame.head(1).with_columns(Season=pl.lit(2030))
        frame = pl.DataFrame({"season": [2026, 2025, 2026], "team1_id": [12, 2, 1], "team2_id": [13, 3, 2]})
        result = self.resolve(
            frame,
            seeds_frame=pl.concat([self.seeds_frame, other_seeds, irrelevant_seeds]),
            slots_frame=pl.concat([self.slots_frame, other_slots]),
        )
        self.assertEqual(result["tourney_slot"].to_list(), ["W16", "W16", None])

    def test_empty_frame_has_typed_metadata(self):
        frame = pl.DataFrame(schema={"season": pl.Int32, "team1_id": pl.Int64, "team2_id": pl.Int64, "note": pl.String})
        result = self.resolve(frame)
        self.assertEqual(result.height, 0)
        self.assertEqual(result.schema["tourney_round"], pl.Int64)
        self.assertEqual(result.schema["team1_seed"], pl.String)
        self.assertEqual(result.schema["season"], pl.Int32)
        self.assertEqual(result.columns[:4], frame.columns)

    def test_bad_inputs_fail_clearly(self):
        frame = pl.DataFrame({"season": [2025], "team1_id": [1], "team2_id": [2]})
        for column in ["team1_seed", "team2_seed", "tourney_slot", "tourney_round"]:
            with self.assertRaisesRegex(ValueError, "output columns"):
                self.resolve(frame.with_columns(**{column: pl.lit(None)}))
        with self.assertRaisesRegex(ValueError, "matchups_frame.*required"):
            self.resolve(frame.drop("team2_id"))
        with self.assertRaisesRegex(ValueError, "seeds_frame.*required"):
            self.resolve(frame, seeds_frame=self.seeds_frame.drop("Seed"))
        with self.assertRaisesRegex(ValueError, "slots_frame.*required"):
            self.resolve(frame, slots_frame=self.slots_frame.drop("Slot"))
        with self.assertRaisesRegex(ValueError, "2025.*no slot"):
            self.resolve(frame, slots_frame=self.slots_frame.clear())
        with self.assertRaisesRegex(ValueError, "Invalid bracket.*2025"):
            self.resolve(frame, seeds_frame=pl.concat([self.seeds_frame, self.seeds_frame.head(1)]))
        with self.assertRaisesRegex(ValueError, "Null seed or slot"):
            self.resolve(frame, seeds_frame=self.seeds_frame.with_columns(Seed=pl.lit(None, dtype=pl.String)))


class WomensHostingTests(unittest.TestCase):
    def setUp(self):
        fixture = BracketTests()
        fixture.setUp()
        self.seeds_frame = fixture.seeds.with_columns(Season=pl.lit(2014))
        self.slots_frame = fixture.slots.with_columns(Season=pl.lit(2014))
        schedule_frame, _ = resolve_bracket(self.seeds_frame, self.slots_frame)
        rows = []
        for slot, game_round in schedule_frame.iter_rows():
            row = dict.fromkeys(OUTPUT_SCHEMA)
            row.update(league="W", season=2014, slot=slot, round=game_round, city_id=10, hosting_status="unknown")
            rows.append(row)
        self.schedule_frame = pl.DataFrame(rows, schema=OUTPUT_SCHEMA)
        self.regular_season_frame = pl.DataFrame(
            {
                "Season": [2014, 2014],
                "DayNum": [1, 2],
                "WTeamID": [1, 1],
                "LTeamID": [90, 91],
                "WLoc": ["H", "H"],
            }
        )
        self.game_cities_frame = self.regular_season_frame.select(
            "Season",
            "DayNum",
            "WTeamID",
            "LTeamID",
        ).with_columns(CRType=pl.lit("Regular"), CityID=pl.lit(10))

    def derive(self, **kwargs):
        return derive_womens_tournament_hosting(
            **{
                name: kwargs.get(name, getattr(self, name))
                for name in (
                    "schedule_frame",
                    "seeds_frame",
                    "slots_frame",
                    "regular_season_frame",
                    "game_cities_frame",
                )
            }
        )

    def test_pod_host_retained_for_visitors_and_first_four(self):
        result = self.derive()
        self.assertEqual(result["host_team_id"].to_list(), [1] * 4)
        self.assertEqual(result["hosting_status"].to_list(), ["host"] * 4)
        self.assertTrue(result["hosting_source"].str.starts_with("inferred:").all())
        self.assertEqual(result["hosting_source_published_date"].null_count(), 4)
        untouched = [column for column in self.schedule_frame.columns if not column.startswith("host")]
        self.assertTrue(result.select(untouched).equals(self.schedule_frame.select(untouched)))
        # Hosting a pod does not require appearing in each game (R1W8 and W16).
        self.assertEqual(result.filter(pl.col("slot") == "R1W8")["host_team_id"].item(), 1)
        reversed_result = self.derive(schedule_frame=self.schedule_frame.reverse())
        self.assertEqual(reversed_result["slot"].to_list(), self.schedule_frame.reverse()["slot"].to_list())

    def test_era_rules_and_preserved_assignments(self):
        # Seed 8 can host a predetermined site in 2014, but needs verification in 2015.
        regular = self.regular_season_frame.with_columns(WTeamID=pl.lit(4))
        cities = self.game_cities_frame.with_columns(WTeamID=pl.lit(4))
        self.assertEqual(
            self.derive(regular_season_frame=regular, game_cities_frame=cities)["host_team_id"].to_list(), [4] * 4
        )
        modern = self.derive(
            schedule_frame=self.schedule_frame.with_columns(season=pl.lit(2015)),
            seeds_frame=self.seeds_frame.with_columns(Season=pl.lit(2015)),
            slots_frame=self.slots_frame.with_columns(Season=pl.lit(2015)),
            regular_season_frame=regular.with_columns(Season=pl.lit(2015)),
            game_cities_frame=cities.with_columns(Season=pl.lit(2015)),
        )
        self.assertEqual(modern["hosting_status"].unique().to_list(), ["unknown"])
        for frame in [
            self.schedule_frame.with_columns(season=pl.lit(2009)),
            self.schedule_frame.with_columns(season=pl.lit(2021), hosting_status=pl.lit("neutral")),
            self.schedule_frame.with_columns(league=pl.lit("M")),
            self.schedule_frame.with_columns(
                host_team_id=pl.lit(4), hosting_status=pl.lit("host"), hosting_source=pl.lit("verified")
            ),
        ]:
            self.assertTrue(self.derive(schedule_frame=frame).equals(frame))

    def test_shared_missing_and_conflicting_evidence_stays_unknown(self):
        competitor_regular = self.regular_season_frame.with_columns(WTeamID=pl.lit(999, dtype=pl.Int64))
        competitor_cities = self.game_cities_frame.with_columns(WTeamID=pl.lit(999, dtype=pl.Int64))
        cases = [
            {"regular_season_frame": self.regular_season_frame.head(1)},
            {
                "regular_season_frame": self.regular_season_frame.with_columns(WTeamID=pl.lit(999)),
                "game_cities_frame": competitor_cities,
            },
            {
                "regular_season_frame": pl.concat([self.regular_season_frame, competitor_regular]),
                "game_cities_frame": pl.concat([self.game_cities_frame, competitor_cities]),
            },
            {
                "schedule_frame": self.schedule_frame.with_columns(
                    city_id=pl.when(pl.col("slot") == "R1W8").then(11).otherwise(10)
                )
            },
            {"schedule_frame": self.schedule_frame.with_columns(city_id=pl.lit(None, dtype=pl.Int64))},
            {"game_cities_frame": self.game_cities_frame.with_columns(CRType=pl.lit("NCAA"))},
        ]
        for changes in cases:
            self.assertEqual(self.derive(**changes)["hosting_status"].unique().to_list(), ["unknown"])

    def test_tied_modal_cities_and_independent_regular_observations(self):
        other_regular = self.regular_season_frame.with_columns(DayNum=pl.col("DayNum") + 2)
        other_cities = self.game_cities_frame.with_columns(DayNum=pl.col("DayNum") + 2, CityID=pl.lit(11))
        result = self.derive(
            regular_season_frame=pl.concat([self.regular_season_frame, other_regular]),
            game_cities_frame=pl.concat([self.game_cities_frame, other_cities]),
        )
        self.assertEqual(result["host_team_id"].to_list(), [1] * 4)
        # Mislabelled NCAA records cannot supply or contaminate home-city evidence.
        fake_cities = self.game_cities_frame.with_columns(CRType=pl.lit("NCAA"), CityID=pl.lit(999))
        self.assertTrue(
            self.derive(game_cities_frame=pl.concat([self.game_cities_frame, fake_cities])).equals(self.derive())
        )
        one_date_result = self.derive(
            regular_season_frame=self.regular_season_frame.with_columns(DayNum=pl.lit(1)),
            game_cities_frame=self.game_cities_frame.with_columns(DayNum=pl.lit(1)),
        )
        self.assertEqual(one_date_result["hosting_status"].unique().to_list(), ["unknown"])

    def test_verified_supplement_overrides_inference(self):
        row = dict.fromkeys(SUPPLEMENT_SCHEMA)
        row.update(
            league="W",
            season=2014,
            slot="R2W1",
            host_team_id=4,
            hosting_status="host",
            source_url="https://example.org/verified",
            source_published_date="2014-03-01",
        )
        result = merge_assignments(self.derive(), pl.DataFrame([row], schema=SUPPLEMENT_SCHEMA))
        self.assertEqual(result.filter(pl.col("slot") == "R2W1")["host_team_id"].item(), 4)


class MergeTests(unittest.TestCase):
    def base(self):
        row = dict.fromkeys(OUTPUT_SCHEMA)
        row.update(league="W", season=2026, slot="R1W1", round=1, hosting_status="unknown")
        return pl.DataFrame([row], schema=OUTPUT_SCHEMA)

    def supplement(self, **values):
        row = dict.fromkeys(SUPPLEMENT_SCHEMA)
        row.update(
            league="W",
            season=2026,
            slot="R1W1",
            source_url="https://example.org/bracket",
            source_published_date="2026-03-15",
        )
        row.update(values)
        return pl.DataFrame([row], schema=SUPPLEMENT_SCHEMA)

    def test_observations_win_and_missing_fields_use_supplement(self):
        base = self.base().with_columns(
            early_day_num=pl.lit(136),
            late_day_num=pl.lit(136),
            date_source=pl.lit("observed"),
        )
        supplement = self.supplement(
            early_day_num=137, late_day_num=138, city_id=10, host_team_id=3163, hosting_status="host"
        )
        with self.assertLogs("march_madness.tournament_schedule", level="WARNING"):
            result = merge_assignments(base, supplement).row(0, named=True)
        self.assertEqual(result["early_day_num"], 136)
        self.assertEqual(result["date_source"], "observed")
        self.assertEqual(result["city_id"], 10)
        self.assertEqual(result["host_team_id"], 3163)
        self.assertEqual(result["hosting_status"], "host")
        # A later Kaggle update replaces both supplemental dates and cities.
        updated = base.with_columns(city_id=pl.lit(11), city_source=pl.lit("observed cities"))
        with self.assertLogs("march_madness.tournament_schedule", level="WARNING"):
            result = merge_assignments(updated, supplement).row(0, named=True)
        self.assertEqual(result["city_id"], 11)
        self.assertEqual(result["host_team_id"], 3163)

    def test_compatible_sources_merge_and_conflicts_fail(self):
        records = pl.concat([self.supplement(city_id=10), self.supplement(early_day_num=136, late_day_num=137)])
        result = merge_assignments(self.base(), records).row(0, named=True)
        self.assertEqual((result["early_day_num"], result["late_day_num"], result["city_id"]), (136, 137, 10))
        with self.assertRaises(ValueError):
            merge_assignments(self.base(), pl.concat([records, self.supplement(city_id=11)]))
        with self.assertRaises(ValueError):
            merge_assignments(self.base(), self.supplement(slot="nonexistent", city_id=10))

    def test_observed_date_inside_published_range_is_not_a_conflict(self):
        base = self.base().with_columns(
            early_day_num=pl.lit(137), late_day_num=pl.lit(137), date_source=pl.lit("observed")
        )
        with self.assertNoLogs("march_madness.tournament_schedule", level="WARNING"):
            result = merge_assignments(base, self.supplement(early_day_num=136, late_day_num=137))
        self.assertEqual(result["early_day_num"].item(), 137)

    def test_neutral_and_unknown_are_distinct(self):
        empty = pl.DataFrame(schema=SUPPLEMENT_SCHEMA)
        self.assertEqual(merge_assignments(self.base(), empty)["hosting_status"].item(), "unknown")
        result = merge_assignments(self.base(), self.supplement(hosting_status="neutral"))
        self.assertEqual(result["hosting_status"].item(), "neutral")
        self.assertIsNone(result["host_team_id"].item())

    def test_invalid_assignments_fail(self):
        for changes in [
            {"early_day_num": 140, "late_day_num": 139},
            {"early_day_num": 140},
            {"city_id": 999},
            {"host_team_id": 3163, "hosting_status": "neutral"},
            {"host_team_id": 999, "hosting_status": "host"},
            {"hosting_status": "invalid"},
            {"source_published_date": "not-a-date"},
        ]:
            with self.assertRaises((ValueError, pl.exceptions.InvalidOperationError)):
                _validate_assignments(self.supplement(**changes), {10}, {"W": {3163}})


@unittest.skipUnless(
    (DATA_DIR / "MNCAATourneySeeds.csv").exists() and (DATA_DIR / SUPPLEMENT_NAME).exists(),
    "Local Kaggle data or researched supplement unavailable",
)
class LocalDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = build_tournament_schedule()

    def test_historical_coverage_and_2026(self):
        historical = self.frame.filter(pl.col("season") < 2026)
        self.assertEqual(historical.filter(pl.col("league") == "M")["date_source"].drop_nulls().len(), 2585)
        self.assertEqual(historical.filter(pl.col("league") == "W")["date_source"].drop_nulls().len(), 1717)
        self.assertEqual(self.frame.filter(pl.col("season") == 2020).height, 0)
        current = self.frame.filter(pl.col("season") == 2026)
        self.assertEqual(current.height, 134)
        self.assertEqual(current["early_day_num"].null_count(), 0)
        self.assertEqual(current["city_id"].null_count(), 0)
        self.assertEqual(current.filter(pl.col("hosting_status") == "unknown").height, 0)
        self.assertEqual(self.frame.select("league", "season", "slot").n_unique(), self.frame.height)
        self.assertEqual(
            historical.filter(pl.col("season") >= 2010)["city_id"].null_count(), 1
        )  # Unplayed 2021 men's slot.
        self.assertEqual(
            historical.filter((pl.col("season") == 2021) & (pl.col("league") == "W"))["hosting_status"]
            .unique()
            .to_list(),
            ["neutral"],
        )

    def test_public_matchup_resolver_on_both_leagues_history(self):
        from march_madness.loader import DataLoader, Files

        for league, expected_games in [("M", 2585), ("W", 1717)]:
            loader = DataLoader(league=league)
            matchups_frame = (
                loader.read(Files.ncaa_tourney_compact_results)
                .filter(pl.col("Season") <= 2025)
                .rename(
                    {
                        "Season": "season",
                        "WTeamID": "team1_id",
                        "LTeamID": "team2_id",
                    }
                )
            )
            result = resolve_tournament_matchups(
                matchups_frame,
                seeds_frame=loader.read(Files.ncaa_tourney_seeds),
                slots_frame=loader.read(Files.ncaa_tourney_slots),
            )
            self.assertEqual(result.height, expected_games)
            self.assertEqual(result["tourney_slot"].null_count(), 0)
            self.assertTrue(result.select(matchups_frame.columns).equals(matchups_frame))
            for _, season_frame in result.group_by("season"):
                self.assertEqual(season_frame["tourney_slot"].n_unique(), season_frame.height)

    def test_host_is_retained_for_visitors_and_first_four(self):
        women = self.frame.filter((pl.col("season") == 2026) & (pl.col("league") == "W"))
        # Neither First Four participant is Duke, but Duke is the site's home team.
        self.assertEqual(women.filter(pl.col("slot") == "Z11")["host_team_id"].item(), 3181)
        self.assertEqual(women.filter(pl.col("slot") == "R1Z6")["host_team_id"].item(), 3181)
        self.assertEqual(women.filter(pl.col("slot") == "R2Z3")["host_team_id"].item(), 3181)
        old = self.frame.filter((pl.col("season") == 2015) & (pl.col("league") == "W") & (pl.col("round") == 1))
        self.assertEqual(old["hosting_status"].unique().to_list(), ["host"])
        self.assertEqual(old["host_team_id"].null_count(), 0)

    def test_historical_womens_verified_exceptions_and_coverage(self):
        women = self.frame.filter(
            (pl.col("league") == "W") & pl.col("season").is_between(2010, 2025) & (pl.col("round") <= 2)
        )
        self.assertEqual(women.filter(pl.col("hosting_status") == "unknown").height, 9)
        for year, slot, host in [
            (2015, "R2W3", 3378),  # South Florida, seed 6, replacing Louisville.
            (2016, "R2W4", 3280),  # Mississippi State, seed 5.
            (2017, "R2Y2", 3243),  # Kansas State, seed 7.
            (2010, "R2W1", 3330),  # Nonparticipating resident host Old Dominion.
            (2012, "R2Y1", 3193),  # Fairfield's Bridgeport home venue, not UConn.
            (2019, "R2Y4", 3150),  # Charlotte's court, not South Carolina's.
            (2025, "R2Z1", 3425),  # Verified Galen host despite inconsistent city data.
            (2025, "R2Z2", 3163),  # UConn uses more than one home city.
        ]:
            row = women.filter((pl.col("season") == year) & (pl.col("slot") == slot))
            self.assertEqual(row["host_team_id"].item(), host)
            self.assertEqual(row["hosting_status"].item(), "host")
            self.assertIsNotNone(row["hosting_source_published_date"].item())
        self.assertTrue(
            women.filter(pl.col("hosting_source").str.starts_with("inferred:"))["hosting_source_published_date"]
            .is_null()
            .all()
        )

    def test_tournament_location_labels_do_not_change_hosting(self):
        from march_madness.loader import DataLoader, Files

        original_read = DataLoader.read

        def changed_labels(loader, config):
            frame = original_read(loader, config)
            if loader.league == "W" and config == Files.ncaa_tourney_compact_results:
                return frame.with_columns(WLoc=pl.lit("H"))
            return frame

        with patch.object(DataLoader, "read", changed_labels):
            result = build_tournament_schedule(league="W")
        self.assertTrue(result.equals(self.frame.filter(pl.col("league") == "W")))

    def test_deterministic_filtered_rebuild_and_data_rollover(self):
        import march_madness.tournament_schedule as module

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for path in DATA_DIR.glob("*.csv"):
                if path.name not in (OUTPUT_NAME, SUPPLEMENT_NAME):
                    (root / path.name).symlink_to(path)
            (root / SUPPLEMENT_NAME).write_bytes((DATA_DIR / SUPPLEMENT_NAME).read_bytes())
            self.frame.write_csv(root / OUTPUT_NAME)
            before = (root / OUTPUT_NAME).read_bytes()
            original_builder = module.build_tournament_schedule
            with (
                patch.object(module, "DATA_DIR", root),
                patch.object(
                    module,
                    "build_tournament_schedule",
                    side_effect=lambda **kwargs: original_builder(data_dir=root, **kwargs),
                ),
            ):
                run_tournament_schedule(league="W", season=2026)
                self.assertEqual(before, (root / OUTPUT_NAME).read_bytes())
                run_tournament_schedule()
                self.assertEqual(before, (root / OUTPUT_NAME).read_bytes())


if __name__ == "__main__":
    unittest.main()
