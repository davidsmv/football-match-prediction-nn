from bisect import bisect_left

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

GOAL_DIFF_WINDOWS = (1, 3, 5, 10)
HEAD_TO_HEAD_WINDOWS = (3, 5)
MAX_REST_DAYS = 10


def match_kickoff(X):
    """Read local kickoff time, ignoring FBRef's parenthesized alternate time."""
    times = X["time"].fillna("00:00").astype(str).str.strip()
    local_time = times.str.extract(
        r"^((?:[01]?\d|2[0-3]):[0-5]\d)(?:\s*\([^)]*\))?$",
        expand=False,
    )
    if local_time.isna().any():
        raise ValueError("Match fixtures contain an invalid kickoff time.")
    kickoff = pd.to_datetime(X["date"], errors="raise") + pd.to_timedelta(
        local_time + ":00", errors="raise"
    )
    if kickoff.isna().any():
        raise ValueError("Every match fixture must have a valid date.")
    return kickoff


class FeatureTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, rare_threshold_percentile=25):
        self.rare_threshold_percentile = rare_threshold_percentile
        self.frequent_referees_ = set()
        self.frequent_teams_ = set()
        self.min_referee_matches_ = None
        self.min_team_matches_ = None
        self.out = pd.DataFrame()  # Store intermediate results for debugging

    def _normalize_column_names(self, X):
        X = X.copy()
        X.columns = (
            X.columns.str.strip()
            .str.lower()
            .str.replace(r"[^\w]+", "_", regex=True)
            .str.strip("_")
        )
        return X

    def _add_season_feature(self, X):
        X = X.copy()
        date_part = pd.to_datetime(X["date"], errors="coerce")
        years = date_part.dt.year
        months = date_part.dt.month
        start_year = np.where(months >= 8, years, years - 1)
        X["season"] = start_year
        return X

    def _dates_to_numeric(self, X):
        X = X.copy()
        date_part = pd.to_datetime(X["date"], errors="coerce")
        X["weekday"] = date_part.dt.weekday + 1
        X["month"] = date_part.dt.month
        X["hour"] = pd.to_numeric(X["time"].str[:2], errors="coerce")
        return X

    def _one_hot_encode_column(self, X, column_name, prefix=None):
        X = X.copy()

        if column_name not in X.columns:
            return X

        dummies = pd.get_dummies(
            X[column_name],
            prefix=prefix or column_name,
            dtype=int
        )

        X = X.drop(columns=[column_name])
        X = pd.concat([X, dummies], axis=1)
        return X

    def _add_cyclical_feature(
        self, X, column_name, period, drop_original=True
    ):
        X = X.copy()

        if column_name not in X.columns:
            return X

        values = pd.to_numeric(X[column_name], errors="coerce")
        radians = 2 * np.pi * (values / period)

        X[f"{column_name}_sin"] = np.sin(radians)
        X[f"{column_name}_cos"] = np.cos(radians)

        if drop_original:
            X = X.drop(columns=[column_name])

        return X

    def _fit_team_encoder(self, X):
        # Count appearances across both home and away columns
        home_counts = X["home"].fillna("Other").value_counts()
        away_counts = X["away"].fillna("Other").value_counts()
        total_counts = home_counts.add(away_counts, fill_value=0)
        # Threshold = percentile of the count distribution
        self.min_team_matches_ = np.percentile(
            total_counts.values, self.rare_threshold_percentile
        )
        self.frequent_teams_ = set(
            total_counts[total_counts >= self.min_team_matches_].index
        )

    def _encode_teams(self, X):
        X = X.copy()
        # Rare teams (below min_team_matches) are grouped into "Other"
        X["home"] = X["home"].fillna("Other").where(
            X["home"].isin(self.frequent_teams_), other="Other"
        )
        X["away"] = X["away"].fillna("Other").where(
            X["away"].isin(self.frequent_teams_), other="Other"
        )
        X = self._one_hot_encode_column(X, "home", prefix="home_team")
        X = self._one_hot_encode_column(X, "away", prefix="away_team")
        return X

    def _fit_referee_encoder(self, X):
        if "referee" not in X.columns:
            self.frequent_referees_ = set()
            return

        referee_counts = X["referee"].fillna("Other").value_counts()
        # Threshold = percentile of the count distribution
        self.min_referee_matches_ = np.percentile(
            referee_counts.values, self.rare_threshold_percentile
        )
        self.frequent_referees_ = set(
            referee_counts[referee_counts >= self.min_referee_matches_].index
        )

    def _encode_referee(self, X):
        X = X.copy()

        if "referee" not in X.columns:
            return X

        # Rare referees (below min_referee_matches) are grouped into "Other"
        X["referee"] = X["referee"].fillna("Other").where(
            X["referee"].isin(self.frequent_referees_), other="Other"
        )
        X = self._one_hot_encode_column(X, "referee", prefix="referee")
        return X

    def _label_home_outcome(self, score):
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
            print(f"Error encoding score '{score}': {e}")
            return None

    def _drop_unnecessary_columns(self, X):
        X = X.copy()
        # TODO check if one of them are necessary for the other features.
        columns_to_drop = [
            "weekday",
            "match_report",
            # Because the home team is included so it will be redundant
            # and cause multicollinearity
            "venue",
            "time",
            "date",
            "score",
            "home_outcome",
            "attendance",
        ]
        existing_cols_to_drop = [
            col for col in columns_to_drop if col in X.columns
        ]
        return X.drop(columns=existing_cols_to_drop)

    def build_new_features(self, X):
        """Build EDA features with the same past-only rules as the pipeline.

        EDA uses all supplied matches as history, but each row only uses earlier
        matches. Pipeline transform instead uses the history saved during fit.
        With no previous season available, PPG defaults to zero; unseen teams
        use the lower-decile PPG of available earlier seasons.
        """
        X = self._add_season_feature(self._normalize_column_names(X))
        features = self._add_match_history_features(X, history=X)
        columns = [
            column for column in features.columns
            if any(name in column for name in (
                "goal_diff_last_", "rest_days", "prev_season_ppg",
                "h2h_balance_last_",
            ))
        ]
        return features[columns]

    def _add_match_history_features(self, X, history=None):
        """Add match features using only results available before each match.

        During transform, only the rows saved during fit are used as history.
        This keeps held-out test results from leaking into other test features.
        """
        if history is None:
            history = self.match_history_
        score_pattern = r"^\s*(\d+)\s*[–-]\s*(\d+)\s*$"

        def score_values(frame):
            scores = frame["score"].astype("string").str.extract(score_pattern)
            return (
                pd.to_numeric(scores[0], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                ),
                pd.to_numeric(scores[1], errors="coerce").to_numpy(
                    dtype=float, na_value=np.nan
                ),
            )

        history_home_goals, history_away_goals = score_values(history)
        history_kickoff = match_kickoff(history)

        # Index each team's past matches by season, and each team-pair's
        # previous meetings. The lists are sorted by kickoff for binary search.
        team_matches = {}
        pair_matches = {}
        points_by_season = {}
        for i, row in enumerate(history.itertuples(index=False)):
            kickoff = history_kickoff.iloc[i]
            if pd.isna(kickoff):
                raise ValueError("Match history requires valid dates.")

            season = getattr(row, "season")
            home_team = getattr(row, "home")
            away_team = getattr(row, "away")
            if pd.isna(home_team) or pd.isna(away_team):
                raise ValueError("Match history requires home and away names.")

            home_goals = history_home_goals[i]
            away_goals = history_away_goals[i]
            goal_diff = (
                home_goals - away_goals
                if np.isfinite(home_goals) and np.isfinite(away_goals)
                else np.nan
            )
            if pd.notna(row.score) and not np.isfinite(goal_diff):
                raise ValueError(f"Invalid match score: {row.score!r}")

            team_matches.setdefault((home_team, season), []).append(
                (kickoff, goal_diff, True)
            )
            team_matches.setdefault((away_team, season), []).append(
                (kickoff, -goal_diff if np.isfinite(goal_diff) else np.nan, False)
            )

            if np.isfinite(goal_diff):
                points_by_season.setdefault((home_team, season), []).append(
                    3.0 if goal_diff > 0 else 1.0 if goal_diff == 0 else 0.0
                )
                points_by_season.setdefault((away_team, season), []).append(
                    3.0 if goal_diff < 0 else 1.0 if goal_diff == 0 else 0.0
                )
                result = float(np.sign(goal_diff))
            else:
                result = np.nan

            pair = tuple(sorted((home_team, away_team)))
            pair_matches.setdefault(pair, []).append(
                (kickoff, home_team, result)
            )

        for records in team_matches.values():
            records.sort(key=lambda item: item[0])
        for records in pair_matches.values():
            records.sort(key=lambda item: item[0])

        season_ppg = {
            key: float(np.mean(points))
            for key, points in points_by_season.items()
        }

        query_kickoff = match_kickoff(X)

        result = {
            **{
                f"home_team_goal_diff_last_{window}": []
                for window in GOAL_DIFF_WINDOWS
            },
            **{
                f"away_team_goal_diff_last_{window}": []
                for window in GOAL_DIFF_WINDOWS
            },
            **{
                f"{side}_team_overall_form_balance_last_{window}": []
                for side in ("home", "away")
                for window in GOAL_DIFF_WINDOWS
            },
            **{
                f"{side}_team_{side}_matches_form_balance_last_{window}": []
                for side in ("home", "away")
                for window in GOAL_DIFF_WINDOWS
            },
            "home_team_rest_days": [],
            "away_team_rest_days": [],
            "home_team_prev_season_ppg": [],
            "away_team_prev_season_ppg": [],
            **{
                f"h2h_balance_last_{window}": []
                for window in HEAD_TO_HEAD_WINDOWS
            },
            "rest_days_diff": [],
            "prev_season_ppg_diff": [],
        }

        known_seasons = sorted(history["season"].dropna().unique())
        for i, row in enumerate(X.itertuples(index=False)):
            kickoff = query_kickoff.iloc[i]
            season = getattr(row, "season")
            home_team = getattr(row, "home")
            away_team = getattr(row, "away")
            if pd.isna(home_team) or pd.isna(away_team):
                raise ValueError(
                    "Match-history features require home and away team names."
                )

            for side, team in (("home", home_team), ("away", away_team)):
                records = team_matches.get((team, season), [])
                prior_count = bisect_left(
                    [record[0] for record in records], kickoff
                )
                prior = records[:prior_count]

                for window in GOAL_DIFF_WINDOWS:
                    recent = [value for _, value, _ in prior[-window:]]
                    result[f"{side}_team_goal_diff_last_{window}"].append(
                        float(np.nansum(recent))
                    )
                    result[
                        f"{side}_team_overall_form_balance_last_{window}"
                    ].append(float(np.nansum(np.sign(recent))))
                    venue_prior = [
                        value for _, value, is_home in prior
                        if is_home == (side == "home")
                    ]
                    result[
                        f"{side}_team_{side}_matches_form_balance_last_{window}"
                    ].append(float(np.nansum(np.sign(venue_prior[-window:]))))

                if prior:
                    rest_days = (
                        kickoff.normalize() - prior[-1][0].normalize()
                    ).days
                    rest_days = min(rest_days, MAX_REST_DAYS)
                else:
                    rest_days = MAX_REST_DAYS
                result[f"{side}_team_rest_days"].append(float(rest_days))

                previous_seasons = [
                    known for known in known_seasons if known < season
                ]
                if previous_seasons:
                    previous_season = previous_seasons[-1]
                    ppg = season_ppg.get((team, previous_season))
                    if ppg is None:
                        previous_values = [
                            value
                            for (known_team, known_season), value
                            in season_ppg.items()
                            if known_season <= previous_season
                        ]
                        ppg = (
                            float(np.quantile(previous_values, 0.1))
                            if previous_values
                            else 0.0
                        )
                else:
                    ppg = 0.0
                result[f"{side}_team_prev_season_ppg"].append(float(ppg))

            result["rest_days_diff"].append(
                result["home_team_rest_days"][-1]
                - result["away_team_rest_days"][-1]
            )
            result["prev_season_ppg_diff"].append(
                result["home_team_prev_season_ppg"][-1]
                - result["away_team_prev_season_ppg"][-1]
            )

            pair = tuple(sorted((home_team, away_team)))
            meetings = pair_matches.get(pair, [])
            prior_count = bisect_left(
                [meeting[0] for meeting in meetings], kickoff
            )
            prior_meetings = meetings[:prior_count]
            for window in HEAD_TO_HEAD_WINDOWS:
                balance = 0.0
                for _, previous_home, previous_result in prior_meetings[-window:]:
                    if np.isfinite(previous_result):
                        balance += (
                            previous_result
                            if previous_home == home_team
                            else -previous_result
                        )
                result[f"h2h_balance_last_{window}"].append(balance)

        # Recompute engineered columns rather than trusting precomputed inputs.
        features = pd.DataFrame(result, index=X.index)
        return pd.concat(
            [X.drop(columns=X.columns.intersection(features.columns)), features],
            axis=1,
        )

    def fit(self, X, y=None):
        X = self._normalize_column_names(X)
        X = self._add_season_feature(X)
        self.match_history_ = X.copy()
        self._fit_referee_encoder(X)
        self._fit_team_encoder(X)
        Xt = self._transform(X.copy())
        self.feature_names_out_ = Xt.columns.to_list()
        return self

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_out_

    def transform(self, X):
        # get_dummies only emits categories present in X, so align to the
        # columns seen at fit time (missing -> 0, unseen -> dropped).
        return self._transform(X).reindex(
            columns=self.feature_names_out_, fill_value=0
        )

    def _transform(self, X):
        X = X.copy()
        X = self._normalize_column_names(X)
        X = self._add_season_feature(X)
        X = self._add_match_history_features(X)
        X = self._dates_to_numeric(X)
        X = self._add_cyclical_feature(
            X, "month", period=12, drop_original=True)
        X = self._add_cyclical_feature(
            X, "hour", period=24, drop_original=True)
        X = self._one_hot_encode_column(X, "day")
        X = self._encode_referee(X)
        X = self._drop_unnecessary_columns(X)
        X = self._encode_teams(X)
        X = self._normalize_column_names(X)
        return X
