"""
Data ingestion pipeline for the World Cup predictor.

Design decisions:
- All data sources are configurable via config/config.yaml so paths and URLs
  never appear as hardcoded strings in source code.
- Network downloads are idempotent: if the file already exists locally it is
  loaded from disk, making the pipeline safe to re-run without re-downloading.
- Raw data is returned as plain DataFrames with minimal transformation so that
  the preprocessing layer owns all business logic.
"""

import logging
from pathlib import Path
from typing import Optional

import pandas as pd
import requests
import yaml

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------


def load_config(config_path: Optional[Path] = None) -> dict:
    """
    Load the project configuration from a YAML file.

    Args:
        config_path: Path to config.yaml. Defaults to config/config.yaml
            relative to the project root (two levels above this file).

    Returns:
        Parsed configuration dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _resolve_raw_dir(config: dict) -> Path:
    """Return the absolute raw data directory from config."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / config["data"]["raw_dir"]


def _resolve_processed_dir(config: dict) -> Path:
    """Return the absolute processed data directory from config."""
    project_root = Path(__file__).resolve().parents[2]
    return project_root / config["data"]["processed_dir"]


# ---------------------------------------------------------------------------
# Download helpers
# ---------------------------------------------------------------------------


def download_file(url: str, output_path: Path, force: bool = False) -> Path:
    """
    Download a file from a URL to disk, skipping if it already exists.

    Args:
        url: Remote URL to download.
        output_path: Local path to write the file to.
        force: If True, re-download even if the file already exists.

    Returns:
        Path to the downloaded file.

    Raises:
        requests.HTTPError: If the HTTP request returns an error status.
    """
    if output_path.exists() and not force:
        logger.info("File already exists, skipping download: %s", output_path)
        return output_path

    output_path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading %s -> %s", url, output_path)

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    logger.info("Saved %d bytes to %s", len(response.content), output_path)
    return output_path


# ---------------------------------------------------------------------------
# Individual loaders
# ---------------------------------------------------------------------------


def load_match_results(path: Path) -> pd.DataFrame:
    """
    Load international football match results from a CSV file.

    Expected columns (martj42/international-football-results schema):
        date, home_team, away_team, home_score, away_score,
        tournament, city, country, neutral

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame with match results. Dates are parsed as datetime objects.
    """
    df = pd.read_csv(
        path,
        parse_dates=["date"],
        dtype={
            "home_team": str,
            "away_team": str,
            "tournament": str,
            "city": str,
            "country": str,
        },
    )
    logger.info("Loaded %d match records from %s", len(df), path)
    return df


EXPECTED_ELO_COLUMNS: frozenset[str] = frozenset(
    {
        "year",
        "snapshot_date",
        "country",
        "rank",
        "country_code",
        "rating",
        "rank_max",
        "rating_max",
        "rank_avg",
        "rating_avg",
        "rank_min",
        "rating_min",
        "matches_total",
        "matches_home",
        "matches_away",
        "matches_neutral",
        "wins",
        "losses",
        "draws",
        "goals_for",
        "goals_against",
        "confederation",
        "is_host",
    }
)


def load_elo_ratings(path: Path) -> pd.DataFrame:
    """
    Load Elo rating snapshots from a CSV file and validate the schema.

    The expected schema is the 23-column eloratings.net historical export format:
        year, snapshot_date, country, rank, country_code, rating,
        rank_max, rating_max, rank_avg, rating_avg, rank_min, rating_min,
        matches_total, matches_home, matches_away, matches_neutral,
        wins, losses, draws, goals_for, goals_against, confederation, is_host

    snapshot_date is always Dec 31 of that year for historical snapshots, plus
    one live snapshot row per team for the current year (e.g. 2026-05-27).

    Args:
        path: Path to the CSV file.

    Returns:
        DataFrame with Elo ratings. snapshot_date is parsed as datetime.

    Raises:
        ValueError: If the file is missing any of the 23 expected columns.
    """
    df = pd.read_csv(path, parse_dates=["snapshot_date"])

    missing = EXPECTED_ELO_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"Elo ratings file is missing expected columns: {sorted(missing)}"
        )

    logger.info(
        "Loaded %d Elo rating records (%d teams) from %s",
        len(df),
        df["country"].nunique(),
        path,
    )
    return df


def load_csv(path: Path, **read_csv_kwargs) -> pd.DataFrame:
    """
    Generic CSV loader with logging.

    Args:
        path: Path to the CSV file.
        **read_csv_kwargs: Extra keyword arguments forwarded to pd.read_csv.

    Returns:
        Loaded DataFrame.
    """
    df = pd.read_csv(path, **read_csv_kwargs)
    logger.info("Loaded %d rows from %s", len(df), path)
    return df


# ---------------------------------------------------------------------------
# Ingestion pipeline
# ---------------------------------------------------------------------------


def ingest_match_results(config: dict, force_download: bool = False) -> pd.DataFrame:
    """
    Ensure the match results dataset is present locally, then load it.

    Downloads from the configured URL if the file is missing (or if
    force_download=True).

    Args:
        config: Project configuration dictionary (from load_config).
        force_download: Re-download even if the file already exists.

    Returns:
        Raw match results DataFrame.
    """
    raw_dir = _resolve_raw_dir(config)
    source = config["data"]["sources"]["match_results"]
    file_path = raw_dir / source["filename"]

    download_file(source["url"], file_path, force=force_download)
    return load_match_results(file_path)


def ingest_elo_ratings(config: dict) -> pd.DataFrame:
    """
    Load the Elo ratings dataset from the local raw data directory.

    The Elo ratings file is expected to already exist on disk (it is checked
    into the repo or placed there manually), so no download step is performed.

    Args:
        config: Project configuration dictionary (from load_config).

    Returns:
        Raw Elo ratings DataFrame.
    """
    raw_dir = _resolve_raw_dir(config)
    source = config["data"]["sources"]["elo_ratings"]
    file_path = raw_dir / source["filename"]

    if not file_path.exists():
        raise FileNotFoundError(
            f"Elo ratings file not found: {file_path}. "
            "Place elo_ratings_wc2026.csv in data/raw/ before running."
        )

    return load_elo_ratings(file_path)


def run_ingestion_pipeline(
    config: Optional[dict] = None,
    force_download: bool = False,
) -> dict[str, pd.DataFrame]:
    """
    Run the full data ingestion pipeline.

    Downloads any missing remote datasets, loads all sources into DataFrames,
    and returns them in a named dictionary ready for the preprocessing stage.

    Args:
        config: Project configuration. If None, loaded from config/config.yaml.
        force_download: Re-download all remote files regardless of cache.

    Returns:
        Dictionary with keys:
            - "match_results": International match history DataFrame.
            - "elo_ratings": Elo rating snapshots DataFrame.
    """
    if config is None:
        config = load_config()

    logger.info("Starting data ingestion pipeline")

    raw_data: dict[str, pd.DataFrame] = {}

    raw_data["match_results"] = ingest_match_results(config, force_download=force_download)
    raw_data["elo_ratings"] = ingest_elo_ratings(config)

    logger.info(
        "Ingestion complete. Loaded %d datasets: %s",
        len(raw_data),
        list(raw_data.keys()),
    )
    return raw_data


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    data = run_ingestion_pipeline()
    for name, df in data.items():
        print(f"{name}: {df.shape[0]:,} rows × {df.shape[1]} cols")
        print(df.head(3).to_string())
        print()
