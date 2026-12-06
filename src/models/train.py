import re

import pandas as pd

from src.utils.path_utils import (add_project_root_to_python_path,
                                  get_data_directory)


class Train:
    PROYECT_ROOT_NAME = "football-match-prediction-nn"
    DATA_DIR = "data"

    def __init__(self):
        pass

    def load_data(self):
        add_project_root_to_python_path(
            self.PROYECT_ROOT_NAME
        )
        path = get_data_directory(self.DATA_DIR)
        frames = []
        for file in sorted(path.glob("*.csv")):
            season_match = re.search(r"fixtures_(\d{4}-\d{4})$", file.stem)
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

    def prepare_target(self):
        pass

    def split_data(self):
        pass

    def train_model(self, X_train, y_train):
        pass

    def evaluate(self, model, X_val, y_val):
        pass

    def main(self):
        df = self.load_data()
        target = self.prepare_target()
        X_train, X_val, y_train, y_val = self.split_data()
        model = self.train_model(X_train, y_train)
        self.evaluate(model, X_val, y_val)