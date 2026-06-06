"""
Feature engineering pipeline for the World Cup predictor.

Design decisions:
- All three features (goal_diff_per_match, win_rate, confederation_strength)
  are computed from the Elo snapshot that was already joined during preprocessing,
  so point-in-time discipline is inherited — no new look-ahead risk is introduced
  here.
- confederation_strength uses only year-end (Dec 31) snapshots rather than the
  live 2026-05-27 snapshot to ensure the average is computed over a consistent
  full-year period for all historical matches.
- Functions take a 'prefix' argument ("home" or "away") so the same logic
  applies to both sides without code duplication.
- Division-by-zero protection: teams with matches_total == 0 receive NaN,
  which the model pipeline imputes rather than silently producing 0.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd

from src.data.ingestion import load_config

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Per-team derived features (applied for both 'home' and 'away')
# ---------------------------------------------------------------------------


def add_goal_difference_per_match(
    matches: pd.DataFrame, prefix: str
) -> pd.DataFrame:
    """
    Add {prefix}_goal_diff_per_match = (goals_for - goals_against) / matches_total.

    Captures a team's historical scoring efficiency in a single normalised
    number. A positive value means the team scores more than it concedes on
    average; negative means the reverse.

    Args:
        matches: DataFrame with columns {prefix}_goals_for,
            {prefix}_goals_against, and {prefix}_matches_total.
        prefix: Column prefix, either "home" or "away".

    Returns:
        DataFrame with the new column added. Original is not mutated.
    """
    matches = matches.copy()
    gf = matches[f"{prefix}_goals_for"]
    ga = matches[f"{prefix}_goals_against"]
    # Replace 0 matches with NaN to avoid silent division-by-zero
    mt = matches[f"{prefix}_matches_total"].replace(0, float("nan"))
    matches[f"{prefix}_goal_diff_per_match"] = (gf - ga) / mt
    return matches


def add_win_rate(matches: pd.DataFrame, prefix: str) -> pd.DataFrame:
    """
    Add {prefix}_win_rate = wins / matches_total.

    Win rate from the most recent year-end snapshot is a compact summary of
    recent competitive form. Values range from 0.0 (no wins) to 1.0 (all wins).

    Args:
        matches: DataFrame with columns {prefix}_wins and {prefix}_matches_total.
        prefix: Column prefix, either "home" or "away".

    Returns:
        DataFrame with the new column added. Original is not mutated.
    """
    matches = matches.copy()
    wins = matches[f"{prefix}_wins"]
    mt = matches[f"{prefix}_matches_total"].replace(0, float("nan"))
    matches[f"{prefix}_win_rate"] = wins / mt
    return matches


# ---------------------------------------------------------------------------
# Confederation strength
# ---------------------------------------------------------------------------


def compute_confederation_strength(elo_df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the average Elo rating per (year, confederation) from year-end snapshots.

    Only Dec-31 snapshots are used so that live intra-year snapshots (e.g., the
    2026-05-27 live snapshot) do not skew the historical confederation baselines
    for earlier matches. All years in the Elo dataset are covered so that every
    historical match can find a valid confederation-strength value.

    Args:
        elo_df: Full Elo ratings DataFrame (must have 'snapshot_date',
            'year', 'confederation', and 'rating' columns).

    Returns:
        DataFrame with columns:
            - year (int)
            - confederation (str)
            - confederation_avg_rating (float, rounded to 1 decimal)
    """
    # Restrict to year-end snapshots (month == 12) to exclude live rows
    year_end = elo_df[elo_df["snapshot_date"].dt.month == 12].copy()

    conf_strength = (
        year_end.groupby(["year", "confederation"])["rating"]
        .mean()
        .round(1)
        .reset_index()
        .rename(columns={"rating": "confederation_avg_rating"})
    )
    logger.info(
        "Computed confederation strength for %d (year, confederation) pairs",
        len(conf_strength),
    )
    return conf_strength


def add_confederation_strength(
    matches: pd.DataFrame,
    conf_strength: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """
    Join the confederation's average Elo rating onto each match row.

    Uses {prefix}_elo_snapshot_year and {prefix}_confederation (both already
    present after preprocessing) to look up confederation_avg_rating. The
    look-up is keyed on the snapshot year that was actually used for that match,
    preserving point-in-time discipline.

    Args:
        matches: Preprocessed matches DataFrame. Must contain
            {prefix}_elo_snapshot_year and {prefix}_confederation columns.
        conf_strength: Output of compute_confederation_strength().
        prefix: Column prefix, either "home" or "away".

    Returns:
        DataFrame with {prefix}_confederation_strength column added.
        Original is not mutated.
    """
    year_col = f"{prefix}_elo_snapshot_year"
    conf_col = f"{prefix}_confederation"
    out_col = f"{prefix}_confederation_strength"

    matches = matches.copy()

    lookup = conf_strength.rename(
        columns={
            "year": year_col,
            "confederation": conf_col,
            "confederation_avg_rating": out_col,
        }
    )
    matches = matches.merge(lookup, on=[year_col, conf_col], how="left")

    n_missing = matches[out_col].isna().sum()
    if n_missing:
        logger.warning(
            "%d rows missing %s after confederation strength join", n_missing, out_col
        )
    return matches


# ---------------------------------------------------------------------------
# Feature engineering pipeline
# ---------------------------------------------------------------------------


def run_feature_pipeline(
    matches: pd.DataFrame,
    elo_df: pd.DataFrame,
    config: Optional[dict] = None,
) -> pd.DataFrame:
    """
    Execute the full feature engineering pipeline.

    Applies all derived features for both the home and away team:
        1. goal_diff_per_match
        2. win_rate
        3. confederation_strength

    Args:
        matches: Preprocessed matches DataFrame (output of
            run_preprocessing_pipeline). Must already have home_*/away_*
            Elo columns joined.
        elo_df: Raw Elo ratings DataFrame (used to build the confederation
            strength lookup).
        config: Project configuration. Loaded from config.yaml if None.

    Returns:
        DataFrame with all engineered features added.
    """
    if config is None:
        config = load_config()

    conf_strength = compute_confederation_strength(elo_df)

    for prefix in ["home", "away"]:
        matches = add_goal_difference_per_match(matches, prefix)
        matches = add_win_rate(matches, prefix)
        matches = add_confederation_strength(matches, conf_strength, prefix)

    logger.info("Feature engineering complete. Output shape: %s", matches.shape)
    return matches


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import logging as _logging
    from src.data.ingestion import run_ingestion_pipeline
    from src.data.preprocessing import run_preprocessing_pipeline

    _logging.basicConfig(level=_logging.INFO, format="%(levelname)s %(message)s")

    raw = run_ingestion_pipeline()
    processed = run_preprocessing_pipeline(raw, save=False)
    featured = run_feature_pipeline(processed, raw["elo_ratings"])

    feature_cols = [
        "home_goal_diff_per_match", "away_goal_diff_per_match",
        "home_win_rate", "away_win_rate",
        "home_confederation_strength", "away_confederation_strength",
    ]
    print(featured[[c for c in feature_cols if c in featured.columns]].describe())
