"""
Unit tests for src/data/preprocessing.py.
"""

from pathlib import Path

import pandas as pd
import pytest

from src.data.preprocessing import (
    _DEFAULT_ELO_FEATURE_COLUMNS,
    add_outcome_label,
    build_elo_lookup,
    drop_duplicate_matches,
    drop_rows_with_missing_scores,
    encode_outcome,
    filter_by_year,
    merge_elo_ratings,
    run_preprocessing_pipeline,
    standardize_team_names,
)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _make_elo_row(
    country: str,
    snapshot_date: str,
    rating: int = 2000,
    rank: int = 10,
    wins: int = 10,
    losses: int = 3,
    draws: int = 2,
    goals_for: int = 30,
    goals_against: int = 12,
    matches_total: int = 15,
    confederation: str = "UEFA",
    is_host: int = 0,
) -> dict:
    """Return one Elo snapshot row as a dict with all feature columns."""
    return {
        "snapshot_date": pd.Timestamp(snapshot_date),
        "country": country,
        "rating": rating,
        "rank": rank,
        "wins": wins,
        "losses": losses,
        "draws": draws,
        "goals_for": goals_for,
        "goals_against": goals_against,
        "matches_total": matches_total,
        "confederation": confederation,
        "is_host": is_host,
        # Extra columns present in the real file (not part of _DEFAULT_ELO_FEATURE_COLUMNS
        # but required by build_elo_lookup since it receives the full DataFrame)
        "year": int(snapshot_date[:4]),
        "country_code": country[:2].upper(),
        "rank_max": rank,
        "rating_max": rating,
        "rank_avg": rank,
        "rating_avg": rating,
        "rank_min": rank,
        "rating_min": rating,
        "matches_home": wins,
        "matches_away": losses,
        "matches_neutral": draws,
    }


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_matches() -> pd.DataFrame:
    """Small match results DataFrame covering all three outcome types."""
    return pd.DataFrame(
        {
            "date": pd.to_datetime(
                ["2022-11-20", "2022-11-21", "2022-11-22", "2022-11-23", "2022-11-24"]
            ),
            "home_team": ["Brazil", "England", "France", "Spain", "Germany"],
            "away_team": ["Serbia", "Iran", "Denmark", "Costa Rica", "Japan"],
            "home_score": [2, 6, 0, 7, 1],
            "away_score": [0, 2, 0, 0, 2],
            "tournament": ["FIFA World Cup"] * 5,
            "neutral": [False] * 5,
        }
    )


@pytest.fixture()
def sample_elo() -> pd.DataFrame:
    """
    Full-schema Elo snapshots for the teams in sample_matches.

    Uses snapshot_date=2022-01-01 so all 2022 match rows get a valid lookup
    (2022-01-01 < 2022-11-20).
    """
    teams = [
        ("Brazil",     2160, 1, 60, 10, 15, 200, 70,  85, "CONMEBOL"),
        ("Serbia",     1850, 20, 30, 20,  5,  90, 70,  55, "UEFA"),
        ("England",    1940, 8,  50, 15, 10, 160, 60,  75, "UEFA"),
        ("Iran",       1710, 35, 25, 25,  5,  70, 80,  55, "AFC"),
        ("France",     2050, 3,  55, 12, 13, 180, 65,  80, "UEFA"),
        ("Spain",      2010, 5,  55, 10, 15, 175, 55,  80, "UEFA"),
        ("Germany",    1990, 6,  52, 12, 11, 170, 60,  75, "UEFA"),
        ("Denmark",    1880, 18, 35, 15,  8, 110, 55,  58, "UEFA"),
        ("Costa Rica", 1700, 40, 22, 25,  3,  65, 75,  50, "CONCACAF"),
        ("Japan",      1750, 30, 28, 22,  5,  80, 72,  55, "AFC"),
    ]
    rows = [
        _make_elo_row(
            country=name,
            snapshot_date="2022-01-01",
            rating=rating,
            rank=rank,
            wins=wins,
            losses=losses,
            draws=draws,
            goals_for=gf,
            goals_against=ga,
            matches_total=mt,
            confederation=conf,
        )
        for name, rating, rank, wins, losses, draws, gf, ga, mt, conf in teams
    ]
    return pd.DataFrame(rows)


@pytest.fixture()
def minimal_config(tmp_path: Path) -> dict:
    return {
        "data": {
            "raw_dir": str(tmp_path / "raw"),
            "processed_dir": str(tmp_path / "processed"),
            "sources": {
                "match_results": {
                    "url": "https://example.com/results.csv",
                    "filename": "international_results.csv",
                },
                "elo_ratings": {"filename": "elo_ratings_wc2026.csv"},
            },
        },
        "preprocessing": {
            "min_year": 2020,
            "outcome_column": "outcome",
            "outcome_labels": {"home_win": "H", "draw": "D", "away_win": "A"},
            "min_matches_per_team": 1,
            "elo_feature_columns": _DEFAULT_ELO_FEATURE_COLUMNS,
        },
    }


# ---------------------------------------------------------------------------
# encode_outcome
# ---------------------------------------------------------------------------


class TestEncodeOutcome:
    def test_home_win(self) -> None:
        assert encode_outcome(3, 1) == "H"

    def test_draw(self) -> None:
        assert encode_outcome(1, 1) == "D"

    def test_away_win(self) -> None:
        assert encode_outcome(0, 2) == "A"

    def test_zero_zero_draw(self) -> None:
        assert encode_outcome(0, 0) == "D"

    def test_large_scores_home_win(self) -> None:
        assert encode_outcome(10, 0) == "H"


# ---------------------------------------------------------------------------
# add_outcome_label
# ---------------------------------------------------------------------------


class TestAddOutcomeLabel:
    def test_outcome_column_created(self, sample_matches: pd.DataFrame) -> None:
        result = add_outcome_label(sample_matches)
        assert "outcome" in result.columns

    def test_correct_values(self, sample_matches: pd.DataFrame) -> None:
        result = add_outcome_label(sample_matches)
        expected = ["H", "H", "D", "H", "A"]
        assert result["outcome"].tolist() == expected

    def test_original_not_mutated(self, sample_matches: pd.DataFrame) -> None:
        original_cols = set(sample_matches.columns)
        add_outcome_label(sample_matches)
        assert set(sample_matches.columns) == original_cols

    def test_raises_on_missing_columns(self) -> None:
        bad_df = pd.DataFrame({"home_team": ["A"], "away_team": ["B"]})
        with pytest.raises(KeyError):
            add_outcome_label(bad_df)


# ---------------------------------------------------------------------------
# filter_by_year
# ---------------------------------------------------------------------------


class TestFilterByYear:
    def test_filters_old_matches(self, sample_matches: pd.DataFrame) -> None:
        result = filter_by_year(sample_matches, min_year=2023)
        assert len(result) == 0

    def test_retains_matches_in_range(self, sample_matches: pd.DataFrame) -> None:
        result = filter_by_year(sample_matches, min_year=2022)
        assert len(result) == len(sample_matches)

    def test_boundary_is_inclusive(self, sample_matches: pd.DataFrame) -> None:
        result = filter_by_year(sample_matches, min_year=2022)
        assert all(result["date"].dt.year >= 2022)


# ---------------------------------------------------------------------------
# drop_rows_with_missing_scores
# ---------------------------------------------------------------------------


class TestDropRowsWithMissingScores:
    def test_drops_nan_score_rows(self, sample_matches: pd.DataFrame) -> None:
        df = sample_matches.copy()
        df.loc[0, "home_score"] = float("nan")
        result = drop_rows_with_missing_scores(df)
        assert len(result) == len(sample_matches) - 1

    def test_clean_df_unchanged(self, sample_matches: pd.DataFrame) -> None:
        result = drop_rows_with_missing_scores(sample_matches)
        assert len(result) == len(sample_matches)


# ---------------------------------------------------------------------------
# standardize_team_names
# ---------------------------------------------------------------------------


class TestStandardizeTeamNames:
    def test_strips_whitespace(self) -> None:
        df = pd.DataFrame({"home_team": ["  Brazil "], "away_team": [" France"]})
        result = standardize_team_names(df, ["home_team", "away_team"])
        assert result["home_team"].iloc[0] == "Brazil"
        assert result["away_team"].iloc[0] == "France"

    def test_ignores_missing_columns(self, sample_matches: pd.DataFrame) -> None:
        result = standardize_team_names(sample_matches, ["nonexistent_col"])
        assert len(result) == len(sample_matches)


# ---------------------------------------------------------------------------
# drop_duplicate_matches
# ---------------------------------------------------------------------------


class TestDropDuplicateMatches:
    def test_removes_duplicates(self, sample_matches: pd.DataFrame) -> None:
        df_with_dup = pd.concat([sample_matches, sample_matches.iloc[[0]]], ignore_index=True)
        result = drop_duplicate_matches(df_with_dup)
        assert len(result) == len(sample_matches)

    def test_no_duplicates_unchanged(self, sample_matches: pd.DataFrame) -> None:
        result = drop_duplicate_matches(sample_matches)
        assert len(result) == len(sample_matches)


# ---------------------------------------------------------------------------
# merge_elo_ratings — column presence
# ---------------------------------------------------------------------------


class TestMergeEloRatingsColumns:
    def test_adds_home_and_away_rating(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        assert "home_rating" in result.columns
        assert "away_rating" in result.columns

    def test_adds_elo_diff(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        assert "elo_diff" in result.columns

    def test_adds_all_feature_columns(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        for col in _DEFAULT_ELO_FEATURE_COLUMNS:
            assert f"home_{col}" in result.columns, f"Missing home_{col}"
            assert f"away_{col}" in result.columns, f"Missing away_{col}"

    def test_adds_snapshot_year_columns(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        assert "home_elo_snapshot_year" in result.columns
        assert "away_elo_snapshot_year" in result.columns

    def test_adds_confederation_columns(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        assert "home_confederation" in result.columns
        assert "away_confederation" in result.columns


# ---------------------------------------------------------------------------
# merge_elo_ratings — correctness
# ---------------------------------------------------------------------------


class TestMergeEloRatingsValues:
    def test_elo_diff_is_home_rating_minus_away_rating(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        valid = result.dropna(subset=["home_rating", "away_rating"])
        expected = valid["home_rating"] - valid["away_rating"]
        pd.testing.assert_series_equal(
            valid["elo_diff"].reset_index(drop=True),
            expected.reset_index(drop=True),
            check_names=False,
        )

    def test_brazil_rating_value(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        brazil_row = result[result["home_team"] == "Brazil"].iloc[0]
        assert brazil_row["home_rating"] == 2160

    def test_confederation_values_correct(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        brazil_row = result[result["home_team"] == "Brazil"].iloc[0]
        assert brazil_row["home_confederation"] == "CONMEBOL"

    def test_snapshot_year_correct(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        # All snapshots are 2022-01-01, so snapshot year should be 2022
        valid = result.dropna(subset=["home_elo_snapshot_year"])
        assert (valid["home_elo_snapshot_year"] == 2022).all()

    def test_unknown_team_produces_nan(self) -> None:
        matches = pd.DataFrame(
            {
                "date": pd.to_datetime(["2022-06-01"]),
                "home_team": ["UnknownNation"],
                "away_team": ["AnotherUnknown"],
            }
        )
        elo = pd.DataFrame([_make_elo_row("Brazil", "2021-12-31")])
        result = merge_elo_ratings(matches, elo)
        assert pd.isna(result["home_rating"].iloc[0])
        assert pd.isna(result["away_rating"].iloc[0])

    def test_no_lookahead_leakage(self, sample_matches: pd.DataFrame) -> None:
        # Snapshot dated AFTER all match dates — must never be used
        future_elo = pd.DataFrame(
            [
                _make_elo_row(team, "2099-01-01", rating=9999)
                for team in [
                    "Brazil", "Serbia", "England", "Iran",
                    "France", "Spain", "Germany", "Denmark", "Costa Rica", "Japan",
                ]
            ]
        )
        result = merge_elo_ratings(sample_matches, future_elo)
        assert result["home_rating"].isna().all()
        assert result["away_rating"].isna().all()

    def test_win_rate_column_available(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo)
        assert "home_wins" in result.columns
        assert "home_matches_total" in result.columns

    def test_custom_feature_columns(
        self, sample_matches: pd.DataFrame, sample_elo: pd.DataFrame
    ) -> None:
        result = merge_elo_ratings(sample_matches, sample_elo, feature_columns=["rating"])
        assert "home_rating" in result.columns
        # Non-requested columns should not be present
        assert "home_wins" not in result.columns


# ---------------------------------------------------------------------------
# run_preprocessing_pipeline (integration)
# ---------------------------------------------------------------------------


class TestRunPreprocessingPipeline:
    def test_returns_dataframe(
        self,
        sample_matches: pd.DataFrame,
        sample_elo: pd.DataFrame,
        minimal_config: dict,
    ) -> None:
        raw = {"match_results": sample_matches, "elo_ratings": sample_elo}
        result = run_preprocessing_pipeline(raw, config=minimal_config, save=False)
        assert isinstance(result, pd.DataFrame)

    def test_outcome_column_present(
        self,
        sample_matches: pd.DataFrame,
        sample_elo: pd.DataFrame,
        minimal_config: dict,
    ) -> None:
        raw = {"match_results": sample_matches, "elo_ratings": sample_elo}
        result = run_preprocessing_pipeline(raw, config=minimal_config, save=False)
        assert "outcome" in result.columns

    def test_all_elo_columns_present(
        self,
        sample_matches: pd.DataFrame,
        sample_elo: pd.DataFrame,
        minimal_config: dict,
    ) -> None:
        raw = {"match_results": sample_matches, "elo_ratings": sample_elo}
        result = run_preprocessing_pipeline(raw, config=minimal_config, save=False)
        for col in _DEFAULT_ELO_FEATURE_COLUMNS:
            assert f"home_{col}" in result.columns
            assert f"away_{col}" in result.columns

    def test_sorted_by_date(
        self,
        sample_matches: pd.DataFrame,
        sample_elo: pd.DataFrame,
        minimal_config: dict,
    ) -> None:
        raw = {"match_results": sample_matches, "elo_ratings": sample_elo}
        result = run_preprocessing_pipeline(raw, config=minimal_config, save=False)
        assert result["date"].is_monotonic_increasing

    def test_save_creates_parquet_file(
        self,
        sample_matches: pd.DataFrame,
        sample_elo: pd.DataFrame,
        minimal_config: dict,
    ) -> None:
        raw = {"match_results": sample_matches, "elo_ratings": sample_elo}
        run_preprocessing_pipeline(raw, config=minimal_config, save=True)
        out = Path(minimal_config["data"]["processed_dir"]) / "matches_processed.parquet"
        assert out.exists()
