"""
Shared utility functions used across the World Cup predictor pipeline.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_config(config_path: Path | None = None) -> dict:
    """
    Load the project YAML configuration file.

    Args:
        config_path: Explicit path to config.yaml. Defaults to
            <project_root>/config/config.yaml.

    Returns:
        Parsed configuration as a nested dictionary.
    """
    if config_path is None:
        config_path = Path(__file__).resolve().parents[2] / "config" / "config.yaml"

    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def setup_logging(level: int = logging.INFO) -> None:
    """
    Configure the root logger with a standard format.

    Args:
        level: Logging level (e.g., logging.INFO, logging.DEBUG).
    """
    logging.basicConfig(
        level=level,
        format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def save_dataframe(df: pd.DataFrame, path: Path, **kwargs: Any) -> None:
    """
    Persist a DataFrame to parquet, creating parent directories as needed.

    Args:
        df: DataFrame to save.
        path: Destination file path (.parquet).
        **kwargs: Extra keyword arguments forwarded to DataFrame.to_parquet.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False, **kwargs)
    logging.getLogger(__name__).info("Saved %d rows to %s", len(df), path)


def load_dataframe(path: Path) -> pd.DataFrame:
    """
    Load a DataFrame from parquet.

    Args:
        path: Path to a .parquet file.

    Returns:
        Loaded DataFrame.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Data file not found: {path}")
    df = pd.read_parquet(path)
    logging.getLogger(__name__).info("Loaded %d rows from %s", len(df), path)
    return df


def get_project_root() -> Path:
    """
    Return the absolute path to the project root directory.

    Returns:
        Project root Path (the directory containing CLAUDE.md / pyproject.toml).
    """
    return Path(__file__).resolve().parents[2]
