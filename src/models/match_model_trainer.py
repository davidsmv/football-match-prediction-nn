import pandas as pd

from src.data.match_data_loader import MatchDataLoader


class MatchModelTrainer:
    def __init__(self, data_loader: MatchDataLoader | None = None):
        self.data_loader = data_loader or MatchDataLoader()
        self.X, self.y = self.load_and_prepare_data()

    def load_and_prepare_data(self) -> tuple[pd.DataFrame, pd.Series]:
        """Load match data and prepare its features and target.

        Errors from loading or preparation are raised, not hidden.
        """
        df = self.data_loader.load()
        return self.prepare_features_and_target(df)

    @staticmethod
    def label_home_outcome(score: str) -> int:
        """Encode the home team's result from a score like ``"2–1"``.

        Returns 1 for a home win, -1 for an away win, and 0 for a draw.
        Raises ValueError if the score is missing or not in that format.
        """
        try:
            home_score, away_score = map(int, score.split("–"))
        except (AttributeError, ValueError) as e:
            raise ValueError(f"Invalid match score: {score!r}") from e

        if home_score > away_score:
            return 1
        if home_score < away_score:
            return -1
        return 0

    def prepare_features_and_target(
            self, df: pd.DataFrame
    ) -> tuple[pd.DataFrame, pd.Series]:
        """Return played matches as features ``X`` and their outcomes ``y``.

        Unplayed fixtures (no score) are excluded. ``X`` keeps the score
        because the feature transformer uses past results.
        """
        X = df[df["score"].notna()]
        y = X["score"].apply(self.label_home_outcome)
        return X, y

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
