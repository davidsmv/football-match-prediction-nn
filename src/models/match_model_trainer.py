import re

import pandas as pd
from loguru import logger

from src.utils.path_utils import (add_project_root_to_python_path,
                                  get_data_directory)


class MatchModelTrainer:
    PROJECT_ROOT_NAME = "football-match-prediction-nn"
    DATA_DIR = "data"

    def __init__(self):
        self.X, self.y = self.load_and_prepare_data()

    def load_and_prepare_data(
            self
    ) -> tuple[pd.DataFrame | None, pd.Series | None]:
        """Load match data and prepare its features and target.

        Returns the feature DataFrame and target Series, or ``(None, None)``
        if loading or preparation fails.
        """
        try:
            df = self.load_data()
            X, y = self.prepare_features_and_target(df)
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            X, y = None, None
        return X, y

    def load_data(self) -> pd.DataFrame:
        """Load match data from CSV files in the data directory.

        Returns a concatenated DataFrame of all match data.
        If loading fails, returns an empty DataFrame.
        """
        add_project_root_to_python_path(
            self.PROJECT_ROOT_NAME
        )
        path = get_data_directory(self.DATA_DIR)
        frames = []
        try:
            for file in sorted(path.glob("*.csv")):
                season_match = re.search(
                    r"fixtures_(\d{4}-\d{4})$",
                    file.stem
                )
                season = season_match.group(1) if season_match else None

                temp_df = pd.read_csv(file)
                temp_df["season"] = season
                frames.append(temp_df)

            df = pd.concat(
                frames, ignore_index=True
            ) if frames else pd.DataFrame()
            # Drop rows where all columns except 'season' are NaN
            cols_to_check = df.columns.difference(["season"])

            df = df.dropna(how="all", subset=cols_to_check)
            return df
        except Exception as e:
            logger.error(f"Error loading data: {e}")
            return pd.DataFrame()

    @staticmethod
    def label_home_outcome(score) -> int | None:
        """Encode the home team's match outcome based on the score.

        Returns 1 if the home team won, -1 if the home team lost,
        0 if the match was a draw, or None if the score is invalid.
        """
        if pd.isna(score):
            return None
        try:
            home_score, away_score = map(int, score.split("–"))
            if home_score > away_score:
                return 1
            elif home_score < away_score:
                return -1
            else:
                return 0
        except Exception as e:
            logger.error(f"Error encoding score '{score}': {e}")
            return None

    def prepare_features_and_target(
            self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame | None, pd.Series | None]:
        """Prepare features and target for model training.

        Returns a tuple of (X, y) where X is the feature DataFrame and y is the
        target Series. If an error occurs, returns (None, None).
        """
        try:
            df_cleaned = df[df["score"].notna()]
            # X = df_cleaned.drop(columns=["score"])
            X = df_cleaned
            y = df_cleaned["score"].apply(self.label_home_outcome)
            return X, y
        except Exception as e:
            logger.error(f"Error preparing features and target: {e}")
            return None, None

    def split_data(
            self, X, y, train_frac: float
    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        df_dates = pd.to_datetime(X["date"], errors="coerce")

        chronological_idx = df_dates.sort_values().index

        split_point = int(len(chronological_idx) * train_frac)

        train_idx = chronological_idx[:split_point]
        test_idx = chronological_idx[split_point:]

        X_train, X_test = X.loc[train_idx], X.loc[test_idx]
        y_train, y_test = y.loc[train_idx], y.loc[test_idx]
        return X_train, X_test, y_train, y_test

    def train_model(self, X_train, y_train):
        pass

    def evaluate_model(self, model, X_val, y_val):
        pass

    def main(
            self,
            train_frac=0.97
    ):
        X_train, X_val, y_train, y_val = self.split_data(
            self.X, self.y, train_frac=train_frac
        )
        model = self.train_model(X_train, y_train)
        self.evaluate_model(model, X_val, y_val)
