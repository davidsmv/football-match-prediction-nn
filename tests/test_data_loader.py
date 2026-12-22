import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.match_data_loader import MatchDataLoader
from src.utils.path_utils import RAW_DATA_DIR


class MatchDataLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)

    def tearDown(self):
        self.temp_dir.cleanup()

    def write_csv(self, name, rows):
        pd.DataFrame(rows, columns=["home", "away", "score"]).to_csv(
            self.data_dir / name, index=False
        )

    def test_combines_seasons_and_drops_only_blank_rows(self):
        self.write_csv("fixtures_2016-2017.csv", [
            ("Arsenal", "Chelsea", "2–1"),
            (None, None, None),
        ])
        self.write_csv("fixtures_2015-2016.csv", [
            ("Liverpool", "Everton", None),
        ])

        df = MatchDataLoader(self.data_dir).load()

        self.assertEqual(df["home"].tolist(), ["Liverpool", "Arsenal"])
        self.assertEqual(df["season"].tolist(), ["2015-2016", "2016-2017"])
        self.assertTrue(pd.isna(df.iloc[0]["score"]))

    def test_missing_or_unexpected_files_raise_clear_errors(self):
        with self.assertRaisesRegex(FileNotFoundError, "not found"):
            MatchDataLoader(self.data_dir / "missing").load()
        with self.assertRaisesRegex(FileNotFoundError, "No CSV files"):
            MatchDataLoader(self.data_dir).load()

        self.write_csv("results.csv", [("Arsenal", "Chelsea", "1–0")])
        with self.assertRaisesRegex(ValueError, "results.csv"):
            MatchDataLoader(self.data_dir).load()

    def test_default_directory_is_project_raw_data(self):
        expected = Path(__file__).resolve().parents[1] / "data" / "raw"
        self.assertEqual(RAW_DATA_DIR, expected)
        self.assertEqual(MatchDataLoader().data_dir, expected)


if __name__ == "__main__":
    unittest.main()
