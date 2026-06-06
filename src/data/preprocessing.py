"""
Data preprocessing pipeline for the World Cup predictor.

Design decisions:
- Outcome labels use single-character codes ("H", "D", "A") that are compact
  for storage and unambiguous for a multiclass classifier.
- Elo ratings are joined on team name + the most recent snapshot *before* each
  match date. This avoids look-ahead leakage that would occur if we used the
  end-of-year snapshot for all matches in that year.
- The processed DataFrame is persisted to data/processed/ so downstream
  stages (feature engineering, training) can reload it without re-running
  the full pipeline.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Outcome encoding
# ---------------------------------------------------------------------------

HOME_WIN = "H"
DRAW = "D"
AWAY_WIN = "A"


def encode_outcome(home_score: int, away_score: int) -> str:
    """
    Encode a match result as a single outcome label.

    Args:
        home_score: Goals scored by the home team.
        away_score: Goals scored by the away team.

    Returns:
        "H" for home win, "D" for draw, "A" for away win.
    """
    if home_score > away_score:
        return HOME_WIN
    elif home_score == away_score:
        return DRAW
    else:
        return AWAY_WIN


def add_outcome_label(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Add an 'outcome' column derived from home_score and away_score.

    Args:
        matches: DataFrame with 'home_score' and 'away_score' columns.

    Returns:
        DataFrame with a new 'outcome' column (values: "H", "D", "A").

    Raises:
        KeyError: If required score columns are missing.
    """
    required = {"home_score", "away_score"}
    missing = required - set(matches.columns)
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    matches = matches.copy()
    matches["outcome"] = matches.apply(
        lambda row: encode_outcome(int(row["home_score"]), int(row["away_score"])),
        axis=1,
    )
    return matches


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def filter_by_year(matches: pd.DataFrame, min_year: int) -> pd.DataFrame:
    """
    Keep only matches on or after min_year.

    Older matches have limited predictive value for modern tournaments because
    squad compositions, coaching styles, and competitive balance have shifted
    significantly. Defaulting to 2000 balances dataset size against relevance.

    Args:
        matches: DataFrame with a 'date' column (datetime).
        min_year: Earliest year to retain (inclusive).

    Returns:
        Filtered DataFrame.
    """
    return matches[matches["date"].dt.year >= min_year].copy()


def drop_rows_with_missing_scores(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where home_score or away_score is NaN.

    Matches without scores cannot be labelled and must be excluded from
    supervised training (they typically represent future/cancelled fixtures).

    Args:
        matches: DataFrame with 'home_score' and 'away_score' columns.

    Returns:
        DataFrame with incomplete score rows removed.
    """
    before = len(matches)
    matches = matches.dropna(subset=["home_score", "away_score"]).copy()
    dropped = before - len(matches)
    if dropped:
        logger.info("Dropped %d rows with missing scores", dropped)
    return matches


def standardize_team_names(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """
    Strip leading/trailing whitespace from team name columns.

    Args:
        df: DataFrame containing team name columns.
        columns: List of column names holding team names.

    Returns:
        DataFrame with cleaned team name columns.
    """
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].str.strip()
    return df


def drop_duplicate_matches(matches: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate rows based on the natural match key.

    Args:
        matches: Match results DataFrame.

    Returns:
        DataFrame with duplicates removed (first occurrence kept).
    """
    key_cols = ["date", "home_team", "away_team"]
    before = len(matches)
    matches = matches.drop_duplicates(subset=key_cols, keep="first")
    dropped = before - len(matches)
    if dropped:
        logger.info("Dropped %d duplicate match rows", dropped)
    return matches


# ---------------------------------------------------------------------------
# Elo rating helpers
# ---------------------------------------------------------------------------

# Default columns extracted from each snapshot row and prefixed home_/away_.
# matches_total is included because derived features (win_rate, goal_diff_per_match)
# need it, but it is NOT itself a predictive feature and should be dropped before
# model training.
_DEFAULT_ELO_FEATURE_COLUMNS: list[str] = [
    "rating",
    "rank",
    "wins",
    "losses",
    "draws",
    "goals_for",
    "goals_against",
    "matches_total",
    "confederation",
    "is_host",
]


def build_elo_lookup(elo_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Pre-index the Elo DataFrame by country to speed up per-match lookups.

    Args:
        elo_df: Full Elo ratings DataFrame (must have 'country' and
            'snapshot_date' columns).

    Returns:
        Dictionary mapping country name -> DataFrame sorted by snapshot_date
        ascending. Each row represents one point-in-time team snapshot.
    """
    lookup: dict[str, pd.DataFrame] = {}
    for country, group in elo_df.groupby("country"):
        lookup[str(country)] = group.sort_values("snapshot_date").reset_index(drop=True)
    return lookup


def _lookup_elo_row(
    lookup: dict[str, pd.DataFrame],
    team: str,
    match_date: pd.Timestamp,
    feature_columns: list[str],
) -> dict:
    """
    Return all Elo feature values for a team from the most recent snapshot
    strictly before match_date.

    Always returns a dict (with None values when no snapshot is available) so
    callers can safely build a DataFrame from a list of these dicts.

    Args:
        lookup: Pre-built country -> sorted-DataFrame index.
        team: Team name (must match the 'country' column in the Elo data).
        match_date: Match date; only snapshots *before* this date are considered.
        feature_columns: Column names to extract from the snapshot row.

    Returns:
        Dict with keys from feature_columns plus 'elo_snapshot_year'.
        All values are None if no valid prior snapshot exists.
    """
    null_result: dict = {col: None for col in feature_columns}
    null_result["elo_snapshot_year"] = None

    if team not in lookup:
        return null_result

    team_df = lookup[team]
    prior = team_df[team_df["snapshot_date"] < match_date]
    if prior.empty:
        return null_result

    row = prior.iloc[-1]
    result: dict = {col: row[col] for col in feature_columns}
    result["elo_snapshot_year"] = int(row["snapshot_date"].year)
    return result


def merge_elo_ratings(
    matches: pd.DataFrame,
    elo_df: pd.DataFrame,
    feature_columns: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Join point-in-time Elo team-state features onto each match row.

    For each match, finds the most recent Elo snapshot for both the home and
    away team that **strictly predates** the match date (no look-ahead leakage).

    Adds columns prefixed with 'home_' and 'away_' for every column in
    feature_columns, plus:
        - home_elo_snapshot_year / away_elo_snapshot_year: the year of the
          snapshot used, needed by the confederation_strength feature.
        - elo_diff: home_rating - away_rating (positive = home favoured).

    Rows where either team's snapshot is unavailable are kept; the added
    columns will contain NaN for that side. The feature engineering stage
    decides how to impute.

    Args:
        matches: Cleaned match results DataFrame with a 'date' column.
        elo_df: Elo ratings DataFrame (full 23-column schema).
        feature_columns: Columns to extract from each snapshot. Defaults to
            _DEFAULT_ELO_FEATURE_COLUMNS. Override via config if desired.

    Returns:
        Matches DataFrame with added home_*/away_* Elo columns.
    """
    if feature_columns is None:
        feature_columns = _DEFAULT_ELO_FEATURE_COLUMNS

    logger.info("Building Elo lookup index…")
    lookup = build_elo_lookup(elo_df)

    logger.info("Merging Elo team-state features onto %d matches…", len(matches))
    matches = matches.copy()

    all_cols = feature_columns + ["elo_snapshot_year"]

    for prefix, team_col in [("home", "home_team"), ("away", "away_team")]:
        rows = matches.apply(
            lambda row, tc=team_col: _lookup_elo_row(
                lookup, row[tc], row["date"], feature_columns
            ),
            axis=1,
        )
        side_df = pd.DataFrame(rows.tolist(), index=matches.index)
        side_df.columns = [f"{prefix}_{c}" for c in all_cols]
        matches = pd.concat([matches, side_df], axis=1)

    # elo_diff is a first-class feature: positive value means the home team
    # has a higher Elo and is therefore the statistical favourite.
    matches["elo_diff"] = matches["home_rating"] - matches["away_rating"]

    n_missing_home = matches["home_rating"].isna().sum()
    n_missing_away = matches["away_rating"].isna().sum()
    logger.info(
        "Elo merge complete. Missing snapshots: home=%d, away=%d",
        n_missing_home,
        n_missing_away,
    )
    return matches


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------


def run_preprocessing_pipeline(
    raw_data: dict[str, pd.DataFrame],
    config: Optional[dict] = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Execute the full preprocessing pipeline and return a clean DataFrame.

    Steps:
        1. Drop rows with missing scores.
        2. Standardize team name formatting.
        3. Remove duplicate matches.
        4. Filter to min_year (configurable).
        5. Encode match outcomes ("H", "D", "A").
        6. Merge point-in-time Elo team-state features (rating, rank, wins,
           losses, draws, goals_for, goals_against, matches_total,
           confederation, is_host) prefixed home_/away_.
        7. Optionally persist to data/processed/matches_processed.parquet.

    Args:
        raw_data: Dict returned by the ingestion pipeline; must contain keys
            "match_results" and "elo_ratings".
        config: Project configuration. Loaded from config.yaml if None.
        save: Whether to save the processed DataFrame to disk.

    Returns:
        Fully preprocessed DataFrame ready for feature engineering.
    """
    if config is None:
        config = load_config()

    prep_cfg = config["preprocessing"]
    min_year: int = prep_cfg["min_year"]
    feature_columns: list[str] = prep_cfg.get(
        "elo_feature_columns", _DEFAULT_ELO_FEATURE_COLUMNS
    )

    matches: pd.DataFrame = raw_data["match_results"]
    elo_df: pd.DataFrame = raw_data["elo_ratings"]

    logger.info("Preprocessing pipeline started. Input: %d rows", len(matches))

    matches = drop_rows_with_missing_scores(matches)
    matches = standardize_team_names(matches, ["home_team", "away_team"])
    matches = drop_duplicate_matches(matches)
    matches = filter_by_year(matches, min_year)
    matches = add_outcome_label(matches)
    matches = merge_elo_ratings(matches, elo_df, feature_columns=feature_columns)

    matches = matches.sort_values("date").reset_index(drop=True)

    logger.info("Preprocessing complete. Output: %d rows", len(matches))

    if save:
        project_root = Path(__file__).resolve().parents[2]
        out_dir = project_root / config["data"]["processed_dir"]
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "matches_processed.parquet"
        matches.to_parquet(out_path, index=False)
        logger.info("Saved processed data to %s", out_path)

    return matches


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    from src.data.ingestion import run_ingestion_pipeline

    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

    raw = run_ingestion_pipeline()
    df = run_preprocessing_pipeline(raw)
    print(df.shape)
    print(df["outcome"].value_counts())
    cols = ["date", "home_team", "away_team", "outcome", "elo_diff",
            "home_rating", "away_rating", "home_confederation"]
    print(df[[c for c in cols if c in df.columns]].head(10).to_string())
