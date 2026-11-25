import ast
import json
from pathlib import Path
import unittest

import numpy as np
import pandas as pd
from sklearn.base import clone, is_classifier
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler

from src.models.feature_transformer import FeatureTransformer
from src.models.football_match_classifier import FootballMatchClassifier
from src.models.torch_mlp_classifier import TorchMLPClassifier


def fixtures(rows):
    frame = pd.DataFrame(rows, columns=["date", "home", "away", "score"])
    frame["time"] = "12:00"
    frame["day"] = "Sat"
    return frame


class FeatureHistoryTests(unittest.TestCase):
    def setUp(self):
        self.train = fixtures([
            ("2023-08-01", "Arsenal", "Chelsea", "2–1"),
            ("2023-08-08", "Liverpool", "Arsenal", "0–3"),
            ("2023-08-15", "Tottenham", "Arsenal", "1–0"),
        ])
        self.test = fixtures([
            ("2023-08-22", "Arsenal", "Chelsea", "0–0"),
            ("2023-08-29", "Chelsea", "Arsenal", "5–0"),
        ])

    def test_form_uses_latest_result_not_previous_matchup(self):
        transformer = FeatureTransformer().fit(self.train)
        result = transformer.transform(self.test).iloc[0]
        self.assertEqual(result["home_team_overall_form_balance_last_1"], -1)
        self.assertEqual(result["home_team_home_matches_form_balance_last_1"], 1)
        self.assertEqual(result["home_team_goal_diff_last_1"], -1)
        self.assertEqual(result["h2h_balance_last_3"], 1)
        self.assertEqual(result["home_team_rest_days"], 7)
        self.assertEqual(result["away_team_rest_days"], 10)
        self.assertEqual(result["rest_days_diff"], -3)

    def test_holdout_scores_and_batch_order_do_not_change_inputs(self):
        transformer = FeatureTransformer().fit(self.train)
        expected = transformer.transform(self.test)
        changed = self.test.copy()
        changed["score"] = "99–0"
        pd.testing.assert_frame_equal(expected, transformer.transform(changed))
        pd.testing.assert_frame_equal(
            expected.iloc[[1]], transformer.transform(self.test.iloc[[1]])
        )
        pd.testing.assert_frame_equal(
            expected.iloc[::-1], transformer.transform(self.test.iloc[::-1])
        )

    def test_shuffled_history_and_repeated_matchups_preserve_rows(self):
        history = pd.concat([self.train, self.test], ignore_index=True)
        history.index = [10, 20, 30, 40, 50]
        first = FeatureTransformer().fit(history).transform(history)
        second = FeatureTransformer().fit(history.iloc[::-1]).transform(history)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(len(first), len(history))
        self.assertEqual(first.index.tolist(), history.index.tolist())
        self.assertNotIn("score", first)
        self.assertTrue(np.isfinite(first.to_numpy(dtype=float)).all())

    def test_unplayed_fixture_and_supplied_target_are_not_model_inputs(self):
        transformer = FeatureTransformer().fit(self.train)
        expected = transformer.transform(self.test)
        future = self.test.drop(columns="score").copy()
        future["home_outcome"] = [1, -1]
        pd.testing.assert_frame_equal(expected, transformer.transform(future))

    def test_promoted_team_ppg_uses_only_earlier_seasons(self):
        history = fixtures([
            ("2022-08-01", "Arsenal", "Chelsea", "1–1"),
            ("2023-08-01", "New Team", "Arsenal", "3–0"),
            ("2024-08-01", "Arsenal", "Chelsea", "9–0"),
        ])
        expected = FeatureTransformer().build_new_features(history)
        changed = history.copy()
        changed.loc[2, "score"] = "0–9"
        actual = FeatureTransformer().build_new_features(changed)
        pd.testing.assert_frame_equal(expected.iloc[:2], actual.iloc[:2])
        self.assertEqual(expected.iloc[1]["home_team_prev_season_ppg"], 1)

    def test_current_and_future_results_do_not_change_earlier_features(self):
        frame = fixtures([
            ("2022-08-01", "Arsenal", "Chelsea", "1–1"),
            ("2023-08-01", "Arsenal", "Chelsea", "1–1"),
        ])
        expected = FeatureTransformer().build_new_features(frame)
        changed = frame.copy()
        changed.loc[1, "score"] = "5–0"
        actual = FeatureTransformer().build_new_features(changed)
        pd.testing.assert_frame_equal(expected, actual)
        self.assertEqual(expected.iloc[0]["home_team_prev_season_ppg"], 0)
        self.assertEqual(expected.iloc[1]["home_team_prev_season_ppg"], 1)
        self.assertEqual(len(expected.columns), 16)

    def test_notebook_and_class_share_feature_calculations(self):
        path = Path(__file__).resolve().parents[1] / "src" / "models"
        notebook = json.loads(
            (path / "model_building.ipynb").read_text(encoding="utf-8")
        )
        source = next(
            "".join(cell.get("source", [])) for cell in notebook["cells"]
            if "def build_new_features(" in "".join(cell.get("source", []))
        )
        tree = ast.parse(source)
        definitions = [
            node for node in tree.body
            if isinstance(node, (ast.ImportFrom, ast.FunctionDef))
        ]
        namespace = {"pd": pd}
        exec(
            compile(ast.Module(body=definitions, type_ignores=[]), str(path), "exec"),
            namespace,
        )
        expected = FeatureTransformer().build_new_features(self.train)
        pd.testing.assert_frame_equal(
            expected, namespace["build_new_features"](self.train)
        )
        transformed = FeatureTransformer().fit(self.train).transform(self.train)
        pd.testing.assert_frame_equal(expected, transformed[expected.columns])


class ValidationTests(unittest.TestCase):
    def test_preprocessing_and_classifier_use_explicit_holdout(self):
        train = fixtures([
            ("2023-08-01", "Arsenal", "Chelsea", "1–1"),
            ("2023-08-08", "Arsenal", "Chelsea", "2–0"),
            ("2023-08-15", "Arsenal", "Chelsea", "0–2"),
        ])
        validation = fixtures([
            ("2023-08-22", "Arsenal", "Chelsea", "99–0"),
            ("2023-08-29", "Arsenal", "Chelsea", "0–99"),
        ])
        preprocessor = Pipeline([
            ("features", FeatureTransformer()),
            ("robust", RobustScaler()),
            ("minmax", MinMaxScaler(clip=True)),
        ])
        X = preprocessor.fit_transform(train)
        center = preprocessor.named_steps["robust"].center_.copy()
        X_val = preprocessor.transform(validation)
        changed = validation.copy()
        changed["score"] = "1–1"
        np.testing.assert_array_equal(X_val, preprocessor.transform(changed))
        np.testing.assert_array_equal(
            center, preprocessor.named_steps["robust"].center_
        )
        self.assertEqual(
            len(preprocessor.named_steps["features"].match_history_), 3
        )
        classifier = TorchMLPClassifier(
            hidden_size=4, epochs=3, random_state=42,
            early_stopping_patience=2,
        )
        classifier.fit(X, [0, 1, -1], X_val=X_val, y_val=[1, -1])
        self.assertGreater(len(classifier.val_losses_), 0)
        self.assertTrue(np.isfinite(classifier.val_losses_).all())
        pipeline = Pipeline([*preprocessor.steps, ("classifier", classifier)])
        self.assertEqual(len(pipeline.predict(validation)), 2)

    def test_validation_input_errors_are_explicit(self):
        X = np.zeros((6, 2))
        y = [-1, 0, 1, -1, 0, 1]
        cases = [
            ({"X_val": X}, "supplied together"),
            ({"X_val": np.zeros((2, 3)), "y_val": [0, 1]}, "feature count"),
            ({"X_val": X[:2], "y_val": [2, 0]}, "unseen class"),
        ]
        for arguments, message in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    TorchMLPClassifier(epochs=1).fit(X, y, **arguments)
        with self.assertRaisesRegex(ValueError, "validation_fraction=0"):
            TorchMLPClassifier(validation_fraction=0.2).fit(
                X, y, X_val=X[:2], y_val=y[:2]
            )

    def test_legacy_array_validation_still_works(self):
        classifier = TorchMLPClassifier(
            hidden_size=3, epochs=1, validation_fraction=0.25,
            early_stopping_patience=2, random_state=42,
        )
        classifier.fit(np.zeros((8, 2)), [-1, 0, 1, -1, 0, 1, -1, 0])
        self.assertEqual(len(classifier.val_losses_), 1)


class WrapperTests(unittest.TestCase):
    def setUp(self):
        self.X = fixtures([
            ("2023-08-01", "Arsenal", "Chelsea", "1–1"),
            ("2023-08-08", "Arsenal", "Chelsea", "2–0"),
            ("2023-08-15", "Chelsea", "Arsenal", "2–0"),
            ("2023-08-22", "Arsenal", "Chelsea", "1–1"),
            ("2023-08-29", "Chelsea", "Arsenal", "99–0"),
            ("2023-09-05", "Arsenal", "Chelsea", "0–99"),
        ])
        self.X.index = [10, 20, 30, 40, 50, 60]
        self.y = pd.Series([0, 1, -1, 0, -1, 1], index=self.X.index)
        self.params = {
            "epochs": 2, "hidden_size": 4, "random_state": 42,
            "validation_fraction": 1 / 3, "early_stopping_patience": 2,
        }

    def test_wrapper_matches_explicit_workflow(self):
        preprocessor = Pipeline([
            ("feature_engineering", FeatureTransformer()),
            ("robust", RobustScaler()),
            ("minmax", MinMaxScaler(clip=True)),
        ])
        X_fit = preprocessor.fit_transform(self.X.iloc[:4], self.y.iloc[:4])
        X_val = preprocessor.transform(self.X.iloc[4:])
        classifier = TorchMLPClassifier(
            epochs=2, hidden_size=4, random_state=42,
            early_stopping_patience=2,
        ).fit(X_fit, self.y.iloc[:4], X_val=X_val, y_val=self.y.iloc[4:])
        model = FootballMatchClassifier(**self.params)
        self.assertIs(model.fit(self.X, self.y), model)
        np.testing.assert_allclose(
            model.predict_proba(self.X),
            classifier.predict_proba(preprocessor.transform(self.X)),
        )
        np.testing.assert_allclose(model.train_losses_, classifier.train_losses_)
        np.testing.assert_allclose(model.val_losses_, classifier.val_losses_)
        history = model.preprocessor_.named_steps["feature_engineering"].match_history_
        self.assertEqual(history.index.tolist(), [10, 20, 30, 40])

    def test_wrapper_sorts_fixtures_and_labels_together(self):
        expected = FootballMatchClassifier(**self.params).fit(self.X, self.y)
        shuffled = [5, 2, 0, 4, 1, 3]
        actual = FootballMatchClassifier(**self.params).fit(
            self.X.iloc[shuffled], self.y.iloc[shuffled]
        )
        np.testing.assert_allclose(
            expected.predict_proba(self.X), actual.predict_proba(self.X)
        )

    def test_fbref_annotated_times_use_local_kickoff(self):
        frame = self.X.copy()
        frame.loc[[10, 20], "date"] = "2023-08-01"
        frame.loc[10, "time"] = "15:00(10:00)"
        frame.loc[20, "time"] = "12:00(07:00)"
        model = FootballMatchClassifier(**self.params).fit(frame, self.y)
        history = model.preprocessor_.named_steps["feature_engineering"].match_history_
        self.assertEqual(history.index.tolist(), [20, 10, 30, 40])
        features = FeatureTransformer().fit(frame).transform(frame)
        self.assertEqual(features.loc[10, "home_team_goal_diff_last_1"], 2)

    def test_pipeline_clone_probabilities_and_holdout_isolation(self):
        pipeline = Pipeline([
            ("classifier", FootballMatchClassifier(**self.params)),
        ])
        self.assertTrue(is_classifier(pipeline))
        copied = clone(pipeline)
        copied.set_params(classifier__hidden_size=3)
        self.assertEqual(copied.get_params()["classifier__hidden_size"], 3)
        pipeline.fit(self.X, self.y)
        model = pipeline.named_steps["classifier"]
        changed = self.X.copy()
        changed.loc[[50, 60], "score"] = "7–7"
        second = clone(pipeline).fit(changed, self.y)
        np.testing.assert_allclose(
            pipeline.predict_proba(self.X), second.predict_proba(self.X)
        )
        before = model.preprocessor_.named_steps["robust"].center_.copy()
        future = self.X.iloc[4:].drop(columns="score")
        probabilities = pipeline.predict_proba(future)
        self.assertEqual(probabilities.shape, (2, 3))
        np.testing.assert_allclose(probabilities.sum(axis=1), 1, atol=1e-6)
        np.testing.assert_array_equal(
            before, model.preprocessor_.named_steps["robust"].center_
        )
        self.assertEqual(len(pipeline.predict(future)), 2)
        self.assertGreaterEqual(pipeline.score(self.X, self.y), 0)

    def test_zero_validation_and_input_errors(self):
        model = FootballMatchClassifier(epochs=1, validation_fraction=0)
        with self.assertRaises(NotFittedError):
            model.predict(self.X)
        model.fit(self.X, self.y)
        self.assertEqual(model.val_losses_, [])
        for fraction in [-0.1, 1, 0.01]:
            with self.subTest(fraction=fraction):
                with self.assertRaises(ValueError):
                    FootballMatchClassifier(
                        validation_fraction=fraction
                    ).fit(self.X, self.y)
        with self.assertRaisesRegex(ValueError, "validation holdout"):
            FootballMatchClassifier(
                validation_fraction=0, early_stopping_patience=2,
            ).fit(self.X, self.y)
        invalid = self.X.copy()
        invalid.loc[10, "date"] = None
        with self.assertRaisesRegex(ValueError, "valid date"):
            FootballMatchClassifier().fit(invalid, self.y)


if __name__ == "__main__":
    unittest.main()
