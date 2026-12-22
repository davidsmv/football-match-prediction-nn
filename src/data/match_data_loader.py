import re
from pathlib import Path

import pandas as pd

from src.utils.path_utils import RAW_DATA_DIR


class MatchDataLoader:
    """Load scraped fixture CSVs into a single DataFrame.

    Each file must be named like ``fixtures_2015-2016.csv``; the season in the
    name is added as a ``season`` column.
    """

    SEASON_PATTERN = re.compile(r"fixtures_(\d{4}-\d{4})")

    def __init__(self, data_dir: Path = RAW_DATA_DIR) -> None:
        self.data_dir = Path(data_dir)

    def load(self) -> pd.DataFrame:
        """Return all fixtures, without rows that contain no match data.

        Raises FileNotFoundError if the directory or its CSVs are missing, and
        ValueError if a CSV name does not contain a season.
        """
        if not self.data_dir.is_dir():
            raise FileNotFoundError(
                f"Data directory not found: {self.data_dir}"
            )

        files = sorted(self.data_dir.glob("*.csv"))
        if not files:
            raise FileNotFoundError(f"No CSV files found in {self.data_dir}")

        df = pd.concat(
            [self._read_season_file(file) for file in files],
            ignore_index=True,
        )
        # "season" comes from the file name, so it is set even on blank rows.
        match_columns = df.columns.difference(["season"])
        return df.dropna(how="all", subset=match_columns)

    def _read_season_file(self, file: Path) -> pd.DataFrame:
        season_match = self.SEASON_PATTERN.fullmatch(file.stem)
        if season_match is None:
            raise ValueError(
                "Expected a file named like 'fixtures_2015-2016.csv', "
                f"got '{file.name}'"
            )
        df = pd.read_csv(file)
        df["season"] = season_match.group(1)
        return df
