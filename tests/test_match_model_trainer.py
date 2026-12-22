import unittest

import pandas as pd

from src.models.match_model_trainer import MatchModelTrainer


class StubLoader:
    def __init__(self, df):
        self.df = df

    def load(self):
        return self.df


class MatchModelTrainerTests(unittest.TestCase):
    def test_labels_played_matches_and_skips_unplayed(self):
        df = pd.DataFrame({"score": ["2–1", "0–0", "1–3", None]})

        trainer = MatchModelTrainer(StubLoader(df))

        self.assertEqual(trainer.y.tolist(), [1, 0, -1])
        self.assertEqual(len(trainer.X), 3)
        self.assertIn("score", trainer.X)

    def test_invalid_score_raises_instead_of_returning_none(self):
        df = pd.DataFrame({"score": ["2–1", "abc"]})

        with self.assertRaisesRegex(ValueError, "'abc'"):
            MatchModelTrainer(StubLoader(df))

    def test_loading_and_missing_column_errors_are_raised(self):
        with self.assertRaises(KeyError):
            MatchModelTrainer(StubLoader(pd.DataFrame({"home": ["Arsenal"]})))

        class FailingLoader:
            def load(self):
                raise FileNotFoundError("No CSV files")

        with self.assertRaisesRegex(FileNotFoundError, "No CSV files"):
            MatchModelTrainer(FailingLoader())


if __name__ == "__main__":
    unittest.main()
