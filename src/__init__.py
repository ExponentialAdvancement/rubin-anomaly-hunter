"""Shared configuration and HTTP helpers for rubin-anomaly-hunter."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config" / "thresholds.yaml"
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "rubin_watch.db"
DEFAULT_TNS_DB_PATH = PROJECT_ROOT / "data" / "tns_cache.db"
DEFAULT_SCHEMAS_DIR = PROJECT_ROOT / "data" / "schemas"
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "reports"


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """Load pipeline thresholds and API endpoints from YAML configuration."""
    path = Path(config_path) if config_path else DEFAULT_CONFIG_PATH
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Invalid configuration structure in {path}")
    return data


def build_retry_session(
    max_retries: int = 3,
    backoff_factor: float = 0.8,
    user_agent: str = "rubin-anomaly-hunter/0.1",
) -> requests.Session:
    """Create a requests.Session configured with exponential backoff retries."""
    session = requests.Session()
    retry = Retry(
        total=max_retries,
        connect=max_retries,
        read=max_retries,
        status=max_retries,
        backoff_factor=backoff_factor,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["HEAD", "GET", "POST"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": user_agent})
    return session


def setup_logging(log_file: Path | None = None, level: int = logging.INFO) -> logging.Logger:
    """Configure root logger for console and optional file output."""
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.append(logging.FileHandler(log_file, encoding="utf-8"))
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
        force=True,
    )
    return logging.getLogger("rubin_anomaly_hunter")
