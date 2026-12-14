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
    merge_assignments,
    resolve_bracket,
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

    def test_host_is_retained_for_visitors_and_first_four(self):
        women = self.frame.filter((pl.col("season") == 2026) & (pl.col("league") == "W"))
        # Neither First Four participant is Duke, but Duke is the site's home team.
        self.assertEqual(women.filter(pl.col("slot") == "Z11")["host_team_id"].item(), 3181)
        self.assertEqual(women.filter(pl.col("slot") == "R1Z6")["host_team_id"].item(), 3181)
        self.assertEqual(women.filter(pl.col("slot") == "R2Z3")["host_team_id"].item(), 3181)
        old = self.frame.filter((pl.col("season") == 2015) & (pl.col("league") == "W") & (pl.col("round") == 1))
        self.assertEqual(old["hosting_status"].unique().to_list(), ["unknown"])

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
