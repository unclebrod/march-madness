"""Focused coverage for historical and hypothetical tournament context."""

import unittest
from unittest.mock import patch

import polars as pl
from polars.testing import assert_frame_equal

from march_madness.game_context import (
    FATIGUE_COLUMNS,
    apply_tournament_hosting,
    derive_game_features,
    derive_prediction_context,
)
from march_madness.tournament_schedule import OUTPUT_SCHEMA


class GameContextTests(unittest.TestCase):
    def setUp(self):
        self.seeds_frame = pl.DataFrame(
            {"Season": [2025] * 5, "Seed": ["W01", "W16a", "W16b", "W08", "W09"], "TeamID": [1, 2, 3, 4, 5]}
        )
        self.slots_frame = pl.DataFrame(
            {
                "Season": [2025] * 4,
                "Slot": ["W16", "R1W1", "R1W8", "R2W1"],
                "StrongSeed": ["W16a", "W01", "W08", "R1W1"],
                "WeakSeed": ["W16b", "W16", "W09", "R1W8"],
            }
        )
        self.schedule_frame = pl.DataFrame(
            [
                {
                    "league": "W",
                    "season": 2025,
                    "slot": slot,
                    "round": round_,
                    "early_day_num": day,
                    "late_day_num": day,
                    "city_id": 10,
                    "host_team_id": host,
                    "hosting_status": "host" if host else "neutral",
                }
                for slot, round_, day, host in (
                    ("W16", 0, 134, None),
                    ("R1W1", 1, 136, 1),
                    ("R1W8", 1, 136, None),
                    ("R2W1", 2, 138, 1),
                )
            ],
            schema=OUTPUT_SCHEMA,
        )
        self.cities_frame = pl.DataFrame(
            {"city_id": [10], "city": ["Venue"], "state": ["AA"], "lat": [40.0], "lng": [-80.0], "elevation": [100.0]}
        )
        self.locations_frame = pl.DataFrame(
            {
                "season": [2025] * 5,
                "team_id": [1, 2, 3, 4, 5],
                "city": ["A", "B", "C", "D", "E"],
                "state": ["AA"] * 5,
                "lat": [40.0, 42.0, 43.0, 44.0, 45.0],
                "lng": [-80.0] * 5,
                "elevation": [100.0, 200.0, 300.0, 400.0, 500.0],
            }
        )
        self.seasons_frame = pl.DataFrame({"Season": [2025], "DayZero": ["11/04/2024"]})
        self.history_frame = pl.DataFrame(
            {
                "season": [2025] * 15,
                "team1_id": [team for team in range(1, 6) for _ in range(3)],
                "team2_id": [99] * 15,
                "day_num": [120, 130, 132] * 5,
                "is_ncaa_tourney": [False] * 15,
            }
        )

    def derive(self, frame=None, **kwargs):
        references = {
            "league": "W",
            "seeds_frame": self.seeds_frame,
            "slots_frame": self.slots_frame,
            "schedule_frame": self.schedule_frame,
            "team_locations_frame": self.locations_frame,
            "cities_frame": self.cities_frame,
            "seasons_frame": self.seasons_frame,
            "historical_games_frame": self.history_frame,
        }
        references.update(kwargs)
        if frame is None:
            frame = pl.DataFrame({"season": [2025], "team1_id": [1], "team2_id": [2]})
        return derive_prediction_context(frame, **references)

    def test_exact_date_hosting_and_first_four_rest(self):
        frame = self.derive()
        row = frame.row(0, named=True)
        self.assertEqual(row["day_num"], 136)
        self.assertEqual(row["day_num_sq"], 136**2)
        self.assertFalse(row["day_num_defaulted"])
        self.assertEqual(str(row["date"]), "2025-03-20")
        self.assertEqual(row["minutes"], 40)
        self.assertTrue(row["team1_home"])
        self.assertEqual(row["team2_loc"], "A")
        self.assertEqual(row["team1_2in3"], 0)
        self.assertEqual(row["team2_2in3"], 1)
        self.assertEqual(row["2in3_diff"], -1)

    def test_unresolved_and_missing_season_defaults_for_both_leagues(self):
        for league in ("M", "W"):
            frame = self.derive(
                pl.DataFrame({"season": [2025, 2030], "team1_id": [1, 1], "team2_id": [900, 2]}),
                league=league,
            )
            self.assertEqual(frame["day_num"].to_list(), [137, 137])
            self.assertEqual(frame["day_num_sq"].to_list(), [137**2] * 2)
            self.assertEqual(frame["day_num_defaulted"].to_list(), [True, True])
            self.assertEqual(frame["is_neutral"].to_list(), [True, True])
            self.assertEqual(frame["hosting_status"].to_list(), ["unknown", "unknown"])
            for name in ("travel_distance_diff", "log_elevation_change_diff", "b2b_diff", "b2b_total"):
                self.assertEqual(frame[name].null_count(), 2)

    def test_preserves_rows_orientation_and_replaces_stale_context(self):
        matchups_frame = pl.DataFrame(
            {
                "season": [2025] * 3,
                "team1_id": [1, 2, 1],
                "team2_id": [2, 1, 2],
                "ID": ["a", "b", "c"],
                "minutes": [55] * 3,
                "day_num": [154] * 3,
                "log_travel_distance_diff": [999.0] * 3,
                "team1_b2b": [1] * 3,
            }
        )
        frame = self.derive(matchups_frame)
        self.assertEqual(frame["ID"].to_list(), ["a", "b", "c"])
        self.assertEqual(frame["minutes"].to_list(), [40] * 3)
        for name in ("travel_distance_diff", "elevation_change_diff", "log_travel_distance_diff", "2in3_diff"):
            a, b, c = frame[name].to_list()
            self.assertAlmostEqual(a, -b)
            self.assertEqual(a, c)
        self.assertEqual(frame["team1_home"].to_list(), [True, False, True])
        assert_frame_equal(frame, self.derive(frame))

    def test_unknown_hosting_is_neutral_even_with_stale_input(self):
        schedule_frame = self.schedule_frame.with_columns(hosting_status=pl.lit("unknown"))
        frame = self.derive(schedule_frame=schedule_frame)
        self.assertFalse(frame["team1_home"].item())
        self.assertTrue(frame["is_neutral"].item())

    def test_missing_geography_does_not_manufacture_relative_advantage(self):
        locations_frame = self.locations_frame.with_columns(
            lat=pl.when(pl.col("team_id") == 2).then(None).otherwise(pl.col("lat")),
            elevation=pl.when(pl.col("team_id") == 2).then(None).otherwise(pl.col("elevation")),
        )
        frame = self.derive(team_locations_frame=locations_frame)
        self.assertEqual(frame["team1_travel_distance"].item(), 0)
        self.assertIsNone(frame["team2_travel_distance"].item())
        self.assertIsNone(frame["travel_distance_diff"].item())
        self.assertIsNone(frame["log_elevation_change_diff"].item())

    def test_missing_venue_uses_home_only_when_host_is_known(self):
        schedule_frame = self.schedule_frame.with_columns(city_id=pl.lit(None, dtype=pl.Int64))
        frame = self.derive(schedule_frame=schedule_frame)
        self.assertEqual(frame["team1_travel_distance"].item(), 0)
        frame = self.derive(schedule_frame=schedule_frame.with_columns(hosting_status=pl.lit("unknown")))
        self.assertIsNone(frame["lat"].item())
        self.assertIsNone(frame["travel_distance_diff"].item())

    def test_ambiguous_schedule_only_nulls_ambiguous_indicators(self):
        schedule_frame = self.schedule_frame.with_columns(
            late_day_num=pl.when(pl.col("slot") == "R1W1").then(137).otherwise(pl.col("late_day_num"))
        )
        frame = self.derive(schedule_frame=schedule_frame)
        self.assertEqual(frame["day_num"].item(), 137)
        self.assertTrue(frame["day_num_defaulted"].item())
        self.assertEqual(frame["team2_b2b"].item(), 0)
        self.assertIsNone(frame["team2_2in3"].item())
        self.assertIsNone(frame["2in3_total"].item())
        self.assertIsNone(frame["fatigue_score_diff"].item())

    def test_missing_prior_slot_date_is_not_replaced_for_rest(self):
        schedule_frame = self.schedule_frame.with_columns(
            early_day_num=pl.when(pl.col("slot") == "W16").then(None).otherwise(pl.col("early_day_num"))
        )
        frame = self.derive(schedule_frame=schedule_frame)
        self.assertIsNone(frame["team2_b2b"].item())
        self.assertEqual(frame["team1_b2b"].item(), 0)

    def test_actual_advancement_and_later_games_do_not_affect_rest(self):
        extra_frame = pl.DataFrame(
            {
                "season": [2025, 2025],
                "team1_id": [2, 2],
                "team2_id": [3, 99],
                "day_num": [135, 154],
                "is_ncaa_tourney": [True, False],
            }
        )
        expected_frame = self.derive()
        actual_frame = self.derive(historical_games_frame=pl.concat([self.history_frame, extra_frame]))
        assert_frame_equal(expected_frame, actual_frame)

    def test_later_round_paths_include_previous_games_for_each_team(self):
        frame = self.derive(pl.DataFrame({"season": [2025], "team1_id": [2], "team2_id": [4]}))
        self.assertEqual(frame["tourney_slot"].item(), "R2W1")
        self.assertEqual(frame["team1_2in3"].item(), 1)
        self.assertEqual(frame["team2_2in3"].item(), 1)
        self.assertEqual(frame["team1_3in4"].item(), 0)

    def test_empty_input(self):
        frame = self.derive(pl.DataFrame(schema={"season": pl.Int64, "team1_id": pl.Int64, "team2_id": pl.Int64}))
        self.assertEqual(frame.height, 0)
        self.assertIn("day_num_sq", frame.columns)
        self.assertIn("log_travel_distance_diff", frame.columns)

    def test_historical_hosting_keeps_observations_and_regular_season(self):
        original_frame = pl.DataFrame(
            {
                "season": [2025] * 3,
                "team1_id": [1, 1, 1],
                "team2_id": [2, 2, 900],
                "is_ncaa_tourney": [False, True, True],
                "team1_loc": ["A", "N", "H"],
                "team2_loc": ["H", "N", "A"],
                "team1_home": [False, False, True],
                "team2_home": [True, False, False],
                "is_neutral": [False, True, False],
                "day_num": [130, 136, 137],
                "minutes": [45, 50, 40],
                "city_id": [99] * 3,
            }
        )
        frame = apply_tournament_hosting(
            original_frame,
            league="W",
            seeds_frame=self.seeds_frame,
            slots_frame=self.slots_frame,
            schedule_frame=self.schedule_frame,
        )
        assert_frame_equal(
            frame.select("minutes", "day_num", "city_id"), original_frame.select("minutes", "day_num", "city_id")
        )
        self.assertEqual(frame["team1_loc"].to_list(), ["A", "H", "N"])
        self.assertEqual(frame["team2_home"].to_list(), [True, False, False])

    def test_numeric_features_signed_log_positive_negative_zero_and_null(self):
        frame = pl.DataFrame(
            {
                "lat": [40.0] * 4,
                "lng": [-80.0] * 4,
                "elevation": [100.0] * 4,
                "team1_lat": [41.0, 40.0, 40.0, None],
                "team2_lat": [40.0, 41.0, 40.0, 40.0],
                "team1_lng": [-80.0] * 4,
                "team2_lng": [-80.0] * 4,
                "team1_elevation": [100.0] * 4,
                "team2_elevation": [100.0] * 4,
                **{f"team{i}_{name}": [0] * 4 for i in (1, 2) for name in FATIGUE_COLUMNS},
            }
        )
        values = derive_game_features(frame)["log_travel_distance_diff"].to_list()
        self.assertGreater(values[0], 0)
        self.assertAlmostEqual(values[0], -values[1])
        self.assertEqual(values[2], 0)
        self.assertIsNone(values[3])

    def test_submission_loading_only_loads_matchups_and_optional_season(self):
        from march_madness.loader import DataLoader, Files

        frames = {
            Files.teams: pl.DataFrame({"TeamID": [1001, 1002], "TeamName": ["A", "B"]}),
            Files.sample_submissions_stage_2: pl.DataFrame(
                {"ID": ["2025_1001_1002", "2026_1001_1002", "2026_3001_3002"], "Pred": [0.5] * 3}
            ),
        }
        with patch.object(DataLoader, "read", lambda _, config: frames[config]):
            frame = DataLoader(league="M").load_test_data()
            self.assertEqual(frame["season"].to_list(), [2025, 2026])
            self.assertEqual(frame["team1_name"].to_list(), ["A", "A"])
            self.assertNotIn("minutes", frame.columns)
            self.assertNotIn("team1_home", frame.columns)
            self.assertEqual(DataLoader(league="M").load_test_data(season=2025).height, 1)

    def test_tuning_uses_prepared_context_and_retains_score_truth(self):
        import optuna

        from march_madness.tune import objective

        train_frame = pl.DataFrame(
            {
                "season": [2025, 2025],
                "team1_id": [1, 1],
                "team2_id": [2, 2],
                "is_ncaa_tourney": [False, True],
                "minutes": [40, 50],
                "team1_score": [70, 80],
                "team2_score": [60, 75],
            }
        )
        prediction_frame = self.derive(train_frame.filter(pl.col("is_ncaa_tourney")))
        seen = []

        class FakeTrainer:
            def __init__(self, **kwargs):
                pass

            def fit(self, frame):
                self.fitted_frame = frame

            def predict(self, frame):
                seen.append(frame)
                return frame.select(
                    pl.col("team1_score").alias("team1_score_mean"),
                    pl.col("team2_score").alias("team2_score_mean"),
                )

        trial = optuna.trial.FixedTrial({})
        with (
            patch("march_madness.tune.PointsPerPossessionTrainer", FakeTrainer),
            patch("march_madness.tune.get_ppp_optuna_params", return_value={}),
        ):
            value = objective(
                trial,
                seed=42,
                league="W",
                frame=train_frame,
                start_season=2025,
                prediction_context_frame=prediction_frame,
            )
        self.assertEqual(value, 0)
        self.assertEqual(seen[0]["minutes"].item(), 40)
        self.assertEqual(trial.user_attrs["season_2025"]["n_games"], 1)

    def test_ppp_preprocessing_imputes_unknown_context(self):
        from march_madness.models.ppp_model import PPP_FEATURE_COLUMNS, make_ppp_pipeline

        training_frame = self.derive(pl.DataFrame({"season": [2025, 2025], "team1_id": [1, 4], "team2_id": [2, 5]}))
        pipeline = make_ppp_pipeline()
        pipeline.fit(training_frame.select(PPP_FEATURE_COLUMNS))
        unknown_frame = self.derive(pl.DataFrame({"season": [2025], "team1_id": [1], "team2_id": [900]}))
        transformed_frame = pipeline.transform(unknown_frame.select(PPP_FEATURE_COLUMNS))
        self.assertFalse(transformed_frame.select(pl.any_horizontal(pl.all().is_null())).item())
        self.assertTrue(all(transformed_frame.select(pl.all().cast(pl.Float64).is_finite().all()).row(0)))
        self.assertEqual(transformed_frame["log_travel_distance_diff"].item(), 0)
        self.assertEqual(transformed_frame["b2b_diff"].item(), 0)
        self.assertEqual(transformed_frame["minutes"].item(), 40)


if __name__ == "__main__":
    unittest.main()
