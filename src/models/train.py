import re

import pandas as pd
from loguru import logger

from src.utils.path_utils import (add_project_root_to_python_path,
                                  get_data_directory)


class Train:
    PROYECT_ROOT_NAME = "football-match-prediction-nn"
    DATA_DIR = "data"

    def __init__(self):
        self.X, self.y = self.load_and_prepare_data()

    def load_and_prepare_data(self):
        try:
            df = self.load_data()
            X, y = self.prepare_features_and_target(df)
        except Exception as e:
            logger.error(f"Error preparing data: {e}")
            X, y = None, None
        return X, y

    def load_data(self):
        add_project_root_to_python_path(
            self.PROYECT_ROOT_NAME
        )
        path = get_data_directory(self.DATA_DIR)
        frames = []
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

    @staticmethod
    def label_home_outcome(score):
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

    def prepare_features_and_target(self, df):
        df_cleaned = df[df["score"].notna()]
        # X = df_cleaned.drop(columns=["score"])
        X = df_cleaned
        y = df_cleaned["score"].apply(self.label_home_outcome)
        return X, y

    def split_data(self, X, y):
        pass

    def train_model(self, X_train, y_train):
        pass

    def evaluate(self, model, X_val, y_val):
        pass

    def main(self):
        X_train, X_val, y_train, y_val = self.split_data(
            self.X, self.y
        )
        model = self.train_model(X_train, y_train)
        self.evaluate(model, X_val, y_val)