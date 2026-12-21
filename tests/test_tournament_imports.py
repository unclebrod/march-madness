"""Regression checks for module dependencies and bracket compatibility exports."""

import subprocess
import sys
import unittest


class TournamentImportTests(unittest.TestCase):
    def test_pure_bracket_module_does_not_import_loader(self):
        self.run_imports(
            "import sys; import march_madness.tournament_bracket; assert 'march_madness.loader' not in sys.modules"
        )

    def test_loader_and_context_import_orders(self):
        for first in ("loader", "game_context", "tournament_schedule"):
            with self.subTest(first=first):
                self.run_imports(
                    f"import march_madness.{first}; "
                    "from march_madness import tournament_bracket as bracket, tournament_schedule as schedule; "
                    "assert all(getattr(schedule, name) is getattr(bracket, name) for name in "
                    "('resolve_bracket', 'resolve_tournament_matchups', 'attach_tournament_schedule', "
                    "'KEY', 'OUTPUT_SCHEMA', 'SUPPLEMENT_SCHEMA'))"
                )

    def run_imports(self, code):
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
