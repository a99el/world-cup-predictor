"""
Unit tests for src/data/ingestion.py.

These tests run fully offline — no network calls are made.
Download behaviour is tested by mocking requests.get so the tests remain
fast and deterministic in CI.
"""

import textwrap
from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from src.data.ingestion import (
    EXPECTED_ELO_COLUMNS,
    download_file,
    load_config,
    load_csv,
    load_elo_ratings,
    load_match_results,
    run_ingestion_pipeline,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def sample_results_csv(tmp_path: Path) -> Path:
    """Write a minimal international results CSV and return its path."""
    content = textwrap.dedent(
        """\
        date,home_team,away_team,home_score,away_score,tournament,city,country,neutral
        2022-11-20,Ecuador,Qatar,2,0,FIFA World Cup,Al Khor,Qatar,False
        2022-11-21,England,Iran,6,2,FIFA World Cup,Al Rayyan,Qatar,False
        2022-11-21,Senegal,Netherlands,0,2,FIFA World Cup,Al Rayyan,Qatar,False
        """
    )
    csv_path = tmp_path / "results.csv"
    csv_path.write_text(content)
    return csv_path


@pytest.fixture()
def sample_elo_csv(tmp_path: Path) -> Path:
    """Write a minimal Elo ratings CSV and return its path."""
    content = textwrap.dedent(
        """\
        year,snapshot_date,country,rank,country_code,rating,rank_max,rating_max,rank_avg,rating_avg,rank_min,rating_min,matches_total,matches_home,matches_away,matches_neutral,wins,losses,draws,goals_for,goals_against,confederation,is_host
        2022,2022-12-31,Brazil,1,BR,2160,1,2168,1,2140,2,2110,20,8,5,7,15,2,3,45,15,CONMEBOL,0
        2022,2022-12-31,Argentina,2,AR,2140,1,2168,2,2120,3,2090,22,9,5,8,16,3,3,50,18,CONMEBOL,0
        2021,2021-12-31,France,1,FR,2050,1,2080,1,2040,2,2010,18,7,5,6,12,3,3,38,14,UEFA,0
        """
    )
    csv_path = tmp_path / "elo.csv"
    csv_path.write_text(content)
    return csv_path


@pytest.fixture()
def minimal_config(tmp_path: Path, sample_results_csv: Path, sample_elo_csv: Path) -> dict:
    """Return a minimal config dict pointing to the temp CSV files."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Copy fixtures into the raw dir under the expected filenames
    results_dest = raw_dir / "international_results.csv"
    elo_dest = raw_dir / "elo_ratings_wc2026.csv"
    results_dest.write_text(sample_results_csv.read_text())
    elo_dest.write_text(sample_elo_csv.read_text())

    return {
        "data": {
            "raw_dir": str(raw_dir),
            "processed_dir": str(tmp_path / "processed"),
            "sources": {
                "match_results": {
                    "url": "https://example.com/results.csv",
                    "filename": "international_results.csv",
                },
                "elo_ratings": {
                    "filename": "elo_ratings_wc2026.csv",
                },
            },
        },
        "preprocessing": {
            "min_year": 2000,
            "outcome_column": "outcome",
            "outcome_labels": {"home_win": "H", "draw": "D", "away_win": "A"},
            "min_matches_per_team": 10,
        },
    }


# ---------------------------------------------------------------------------
# load_match_results
# ---------------------------------------------------------------------------


class TestLoadMatchResults:
    def test_returns_dataframe(self, sample_results_csv: Path) -> None:
        df = load_match_results(sample_results_csv)
        assert isinstance(df, pd.DataFrame)

    def test_row_count(self, sample_results_csv: Path) -> None:
        df = load_match_results(sample_results_csv)
        assert len(df) == 3

    def test_date_column_is_datetime(self, sample_results_csv: Path) -> None:
        df = load_match_results(sample_results_csv)
        assert pd.api.types.is_datetime64_any_dtype(df["date"])

    def test_expected_columns_present(self, sample_results_csv: Path) -> None:
        df = load_match_results(sample_results_csv)
        for col in ["date", "home_team", "away_team", "home_score", "away_score"]:
            assert col in df.columns, f"Missing column: {col}"


# ---------------------------------------------------------------------------
# load_elo_ratings
# ---------------------------------------------------------------------------


class TestLoadEloRatings:
    def test_returns_dataframe(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        assert isinstance(df, pd.DataFrame)

    def test_row_count(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        assert len(df) == 3

    def test_snapshot_date_is_datetime(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        assert pd.api.types.is_datetime64_any_dtype(df["snapshot_date"])

    def test_rating_column_is_numeric(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        assert pd.api.types.is_numeric_dtype(df["rating"])

    def test_all_23_columns_present(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        assert EXPECTED_ELO_COLUMNS.issubset(set(df.columns))

    def test_feature_columns_present(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        for col in ["wins", "losses", "draws", "goals_for", "goals_against",
                    "matches_total", "confederation", "is_host", "rank"]:
            assert col in df.columns, f"Missing column: {col}"

    def test_numeric_stat_columns(self, sample_elo_csv: Path) -> None:
        df = load_elo_ratings(sample_elo_csv)
        for col in ["wins", "losses", "draws", "goals_for", "goals_against", "matches_total"]:
            assert pd.api.types.is_numeric_dtype(df[col]), f"{col} should be numeric"

    def test_raises_on_missing_column(self, tmp_path: Path) -> None:
        # Write a CSV that omits the 'wins' column
        incomplete = textwrap.dedent(
            """\
            year,snapshot_date,country,rank,country_code,rating
            2022,2022-12-31,Brazil,1,BR,2160
            """
        )
        bad_path = tmp_path / "bad_elo.csv"
        bad_path.write_text(incomplete)
        with pytest.raises(ValueError, match="missing expected columns"):
            load_elo_ratings(bad_path)

    def test_loads_real_elo_file(self) -> None:
        """Smoke-test against the actual data file in data/raw/."""
        from pathlib import Path as _Path
        real_path = _Path(__file__).resolve().parents[1] / "data" / "raw" / "elo_ratings_wc2026.csv"
        if not real_path.exists():
            pytest.skip("Real Elo file not present")
        df = load_elo_ratings(real_path)
        assert df.shape == (4683, 23)
        assert df["country"].nunique() == 48


# ---------------------------------------------------------------------------
# load_csv (generic)
# ---------------------------------------------------------------------------


class TestLoadCsv:
    def test_loads_any_csv(self, tmp_path: Path) -> None:
        p = tmp_path / "test.csv"
        p.write_text("a,b\n1,2\n3,4\n")
        df = load_csv(p)
        assert df.shape == (2, 2)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_csv(tmp_path / "nonexistent.csv")


# ---------------------------------------------------------------------------
# download_file
# ---------------------------------------------------------------------------


class TestDownloadFile:
    def test_skips_if_exists(self, tmp_path: Path) -> None:
        existing = tmp_path / "file.csv"
        existing.write_text("data")

        with patch("src.data.ingestion.requests.get") as mock_get:
            result = download_file("https://example.com/data.csv", existing)
            mock_get.assert_not_called()

        assert result == existing

    def test_downloads_if_missing(self, tmp_path: Path) -> None:
        dest = tmp_path / "new_file.csv"
        mock_response = MagicMock()
        mock_response.content = b"col1,col2\n1,2\n"
        mock_response.raise_for_status = MagicMock()

        with patch("src.data.ingestion.requests.get", return_value=mock_response):
            result = download_file("https://example.com/data.csv", dest)

        assert dest.exists()
        assert dest.read_bytes() == b"col1,col2\n1,2\n"
        assert result == dest

    def test_force_redownload(self, tmp_path: Path) -> None:
        existing = tmp_path / "file.csv"
        existing.write_text("old data")

        mock_response = MagicMock()
        mock_response.content = b"new data"
        mock_response.raise_for_status = MagicMock()

        with patch("src.data.ingestion.requests.get", return_value=mock_response):
            download_file("https://example.com/data.csv", existing, force=True)

        assert existing.read_bytes() == b"new data"


# ---------------------------------------------------------------------------
# run_ingestion_pipeline (integration-style, no network)
# ---------------------------------------------------------------------------


class TestRunIngestionPipeline:
    def test_returns_dict_with_expected_keys(self, minimal_config: dict) -> None:
        # Patch download_file to avoid HTTP; the files already exist in tmp raw_dir
        with patch("src.data.ingestion.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, path, force=False: path
            result = run_ingestion_pipeline(config=minimal_config)

        assert "match_results" in result
        assert "elo_ratings" in result

    def test_dataframes_are_non_empty(self, minimal_config: dict) -> None:
        with patch("src.data.ingestion.download_file") as mock_dl:
            mock_dl.side_effect = lambda url, path, force=False: path
            result = run_ingestion_pipeline(config=minimal_config)

        assert len(result["match_results"]) > 0
        assert len(result["elo_ratings"]) > 0


# ---------------------------------------------------------------------------
# load_config
# ---------------------------------------------------------------------------


class TestLoadConfig:
    def test_loads_real_config(self) -> None:
        cfg = load_config()
        assert "data" in cfg
        assert "preprocessing" in cfg
        assert "model" in cfg

    def test_sources_present(self) -> None:
        cfg = load_config()
        assert "match_results" in cfg["data"]["sources"]
        assert "elo_ratings" in cfg["data"]["sources"]
