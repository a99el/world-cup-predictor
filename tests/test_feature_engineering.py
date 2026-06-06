"""
Unit tests for src/features/feature_engineering.py.
"""

import pandas as pd
import pytest

from src.features.feature_engineering import (
    add_confederation_strength,
    add_goal_difference_per_match,
    add_win_rate,
    compute_confederation_strength,
    run_feature_pipeline,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def processed_matches() -> pd.DataFrame:
    """
    Simulated output of run_preprocessing_pipeline: match rows with all
    home_*/away_* Elo columns and elo_snapshot_year columns present.
    """
    return pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-11-20", "2022-11-21", "2022-11-22"]),
            "home_team": ["Brazil", "England", "France"],
            "away_team": ["Serbia", "Iran", "Denmark"],
            "outcome": ["H", "H", "D"],
            # Home side Elo columns
            "home_rating": [2160.0, 1940.0, 2050.0],
            "home_wins": [60, 50, 55],
            "home_losses": [10, 15, 12],
            "home_draws": [15, 10, 13],
            "home_goals_for": [200, 160, 180],
            "home_goals_against": [70, 60, 65],
            "home_matches_total": [85, 75, 80],
            "home_confederation": ["CONMEBOL", "UEFA", "UEFA"],
            "home_elo_snapshot_year": [2021, 2021, 2021],
            "home_is_host": [0, 0, 0],
            # Away side Elo columns
            "away_rating": [1850.0, 1710.0, 1880.0],
            "away_wins": [30, 25, 35],
            "away_losses": [20, 25, 15],
            "away_draws": [5, 5, 8],
            "away_goals_for": [90, 70, 110],
            "away_goals_against": [70, 80, 55],
            "away_matches_total": [55, 55, 58],
            "away_confederation": ["UEFA", "AFC", "UEFA"],
            "away_elo_snapshot_year": [2021, 2021, 2021],
            "away_is_host": [0, 0, 0],
            "elo_diff": [310.0, 230.0, 170.0],
        }
    )


@pytest.fixture()
def elo_df() -> pd.DataFrame:
    """
    Minimal Elo DataFrame with year-end (Dec 31) snapshots for building
    confederation strength lookup. Covers UEFA and CONMEBOL in 2021.
    """
    return pd.DataFrame(
        {
            "year": [2021, 2021, 2021, 2021, 2021],
            "snapshot_date": pd.to_datetime(
                ["2021-12-31", "2021-12-31", "2021-12-31", "2021-12-31", "2021-12-31"]
            ),
            "country": ["Brazil", "Argentina", "France", "England", "Spain"],
            "rating": [2100, 2090, 2050, 1940, 2010],
            "confederation": ["CONMEBOL", "CONMEBOL", "UEFA", "UEFA", "UEFA"],
        }
    )


@pytest.fixture()
def conf_strength(elo_df: pd.DataFrame) -> pd.DataFrame:
    return compute_confederation_strength(elo_df)


# ---------------------------------------------------------------------------
# add_goal_difference_per_match
# ---------------------------------------------------------------------------


class TestAddGoalDifferencePerMatch:
    def test_column_created(self, processed_matches: pd.DataFrame) -> None:
        result = add_goal_difference_per_match(processed_matches, "home")
        assert "home_goal_diff_per_match" in result.columns

    def test_correct_value(self, processed_matches: pd.DataFrame) -> None:
        result = add_goal_difference_per_match(processed_matches, "home")
        # Brazil: (200 - 70) / 85 ≈ 1.529
        expected = (200 - 70) / 85
        assert abs(result["home_goal_diff_per_match"].iloc[0] - expected) < 1e-6

    def test_negative_value_possible(self, processed_matches: pd.DataFrame) -> None:
        # Iran away: (70 - 80) / 55 ≈ -0.182
        result = add_goal_difference_per_match(processed_matches, "away")
        iran_row = result[result["away_team"] == "Iran"].iloc[0]
        assert iran_row["away_goal_diff_per_match"] < 0

    def test_zero_matches_produces_nan(self, processed_matches: pd.DataFrame) -> None:
        df = processed_matches.copy()
        df["home_matches_total"] = 0
        result = add_goal_difference_per_match(df, "home")
        assert result["home_goal_diff_per_match"].isna().all()

    def test_original_not_mutated(self, processed_matches: pd.DataFrame) -> None:
        cols_before = set(processed_matches.columns)
        add_goal_difference_per_match(processed_matches, "home")
        assert set(processed_matches.columns) == cols_before

    def test_works_for_away_prefix(self, processed_matches: pd.DataFrame) -> None:
        result = add_goal_difference_per_match(processed_matches, "away")
        assert "away_goal_diff_per_match" in result.columns


# ---------------------------------------------------------------------------
# add_win_rate
# ---------------------------------------------------------------------------


class TestAddWinRate:
    def test_column_created(self, processed_matches: pd.DataFrame) -> None:
        result = add_win_rate(processed_matches, "home")
        assert "home_win_rate" in result.columns

    def test_correct_value(self, processed_matches: pd.DataFrame) -> None:
        result = add_win_rate(processed_matches, "home")
        # Brazil: 60 / 85 ≈ 0.706
        expected = 60 / 85
        assert abs(result["home_win_rate"].iloc[0] - expected) < 1e-6

    def test_range_zero_to_one(self, processed_matches: pd.DataFrame) -> None:
        result = add_win_rate(processed_matches, "home")
        valid = result["home_win_rate"].dropna()
        assert (valid >= 0).all()
        assert (valid <= 1).all()

    def test_zero_matches_produces_nan(self, processed_matches: pd.DataFrame) -> None:
        df = processed_matches.copy()
        df["home_matches_total"] = 0
        result = add_win_rate(df, "home")
        assert result["home_win_rate"].isna().all()

    def test_works_for_away_prefix(self, processed_matches: pd.DataFrame) -> None:
        result = add_win_rate(processed_matches, "away")
        assert "away_win_rate" in result.columns


# ---------------------------------------------------------------------------
# compute_confederation_strength
# ---------------------------------------------------------------------------


class TestComputeConfederationStrength:
    def test_returns_dataframe(self, elo_df: pd.DataFrame) -> None:
        result = compute_confederation_strength(elo_df)
        assert isinstance(result, pd.DataFrame)

    def test_expected_columns(self, elo_df: pd.DataFrame) -> None:
        result = compute_confederation_strength(elo_df)
        assert "year" in result.columns
        assert "confederation" in result.columns
        assert "confederation_avg_rating" in result.columns

    def test_conmebol_average(self, elo_df: pd.DataFrame) -> None:
        result = compute_confederation_strength(elo_df)
        conmebol = result[(result["year"] == 2021) & (result["confederation"] == "CONMEBOL")]
        assert len(conmebol) == 1
        # Brazil 2100 + Argentina 2090 → avg 2095
        assert abs(conmebol["confederation_avg_rating"].iloc[0] - 2095.0) < 0.2

    def test_uefa_average(self, elo_df: pd.DataFrame) -> None:
        result = compute_confederation_strength(elo_df)
        uefa = result[(result["year"] == 2021) & (result["confederation"] == "UEFA")]
        assert len(uefa) == 1
        # France 2050 + England 1940 + Spain 2010 → avg ≈ 2000
        expected = (2050 + 1940 + 2010) / 3
        assert abs(uefa["confederation_avg_rating"].iloc[0] - round(expected, 1)) < 0.2

    def test_excludes_live_snapshots(self) -> None:
        # Add a live (non-Dec-31) snapshot — it should not affect the average
        df = pd.DataFrame(
            {
                "year": [2021, 2021, 2026],
                "snapshot_date": pd.to_datetime(
                    ["2021-12-31", "2021-12-31", "2026-05-27"]
                ),
                "country": ["Brazil", "Argentina", "Brazil"],
                "rating": [2100, 2090, 9999],
                "confederation": ["CONMEBOL", "CONMEBOL", "CONMEBOL"],
            }
        )
        result = compute_confederation_strength(df)
        conmebol_2021 = result[
            (result["year"] == 2021) & (result["confederation"] == "CONMEBOL")
        ]
        assert abs(conmebol_2021["confederation_avg_rating"].iloc[0] - 2095.0) < 0.2
        # 2026 live snapshot should produce no entry (month != 12)
        assert len(result[result["year"] == 2026]) == 0


# ---------------------------------------------------------------------------
# add_confederation_strength
# ---------------------------------------------------------------------------


class TestAddConfederationStrength:
    def test_column_added(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        result = add_confederation_strength(processed_matches, conf_strength, "home")
        assert "home_confederation_strength" in result.columns

    def test_conmebol_value_correct(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        result = add_confederation_strength(processed_matches, conf_strength, "home")
        brazil_row = result[result["home_team"] == "Brazil"].iloc[0]
        expected = (2100 + 2090) / 2
        assert abs(brazil_row["home_confederation_strength"] - expected) < 0.2

    def test_uefa_value_correct(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        result = add_confederation_strength(processed_matches, conf_strength, "home")
        england_row = result[result["home_team"] == "England"].iloc[0]
        expected = (2050 + 1940 + 2010) / 3
        assert abs(england_row["home_confederation_strength"] - round(expected, 1)) < 0.2

    def test_works_for_away_prefix(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        result = add_confederation_strength(processed_matches, conf_strength, "away")
        assert "away_confederation_strength" in result.columns

    def test_missing_confederation_yields_nan(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        # AFC confederation has no entry in conf_strength fixture
        result = add_confederation_strength(processed_matches, conf_strength, "away")
        iran_row = result[result["away_team"] == "Iran"].iloc[0]
        assert pd.isna(iran_row["away_confederation_strength"])

    def test_original_not_mutated(
        self,
        processed_matches: pd.DataFrame,
        conf_strength: pd.DataFrame,
    ) -> None:
        cols_before = set(processed_matches.columns)
        add_confederation_strength(processed_matches, conf_strength, "home")
        assert set(processed_matches.columns) == cols_before


# ---------------------------------------------------------------------------
# run_feature_pipeline (integration)
# ---------------------------------------------------------------------------


class TestRunFeaturePipeline:
    def test_returns_dataframe(
        self,
        processed_matches: pd.DataFrame,
        elo_df: pd.DataFrame,
    ) -> None:
        result = run_feature_pipeline(processed_matches, elo_df)
        assert isinstance(result, pd.DataFrame)

    def test_all_derived_columns_present(
        self,
        processed_matches: pd.DataFrame,
        elo_df: pd.DataFrame,
    ) -> None:
        result = run_feature_pipeline(processed_matches, elo_df)
        expected = [
            "home_goal_diff_per_match",
            "away_goal_diff_per_match",
            "home_win_rate",
            "away_win_rate",
            "home_confederation_strength",
            "away_confederation_strength",
        ]
        for col in expected:
            assert col in result.columns, f"Missing column: {col}"

    def test_row_count_unchanged(
        self,
        processed_matches: pd.DataFrame,
        elo_df: pd.DataFrame,
    ) -> None:
        result = run_feature_pipeline(processed_matches, elo_df)
        assert len(result) == len(processed_matches)

    def test_point_in_time_respected(
        self,
        processed_matches: pd.DataFrame,
    ) -> None:
        # Build an Elo DF where only 2022 data exists. Matches use 2021 snapshot
        # year (set in processed_matches fixture) → confederation lookup should
        # miss and return NaN (2021 year not in this elo_df).
        future_elo = pd.DataFrame(
            {
                "year": [2022, 2022],
                "snapshot_date": pd.to_datetime(["2022-12-31", "2022-12-31"]),
                "country": ["Brazil", "France"],
                "rating": [2200, 2100],
                "confederation": ["CONMEBOL", "UEFA"],
            }
        )
        result = run_feature_pipeline(processed_matches, future_elo)
        # 2021 snapshots not in future_elo → confederation_strength should be NaN
        assert result["home_confederation_strength"].isna().all()
