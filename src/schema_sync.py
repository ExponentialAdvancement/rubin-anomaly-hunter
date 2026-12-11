"""Dynamic Fink LSST tag, block, and endpoint schema synchronization."""

from __future__ import annotations

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import DEFAULT_SCHEMAS_DIR, build_retry_session, load_config, setup_logging

logger = logging.getLogger(__name__)

SCHEMA_ENDPOINTS: dict[str, str] = {
    "sources": "/api/v1/sources",
    "objects": "/api/v1/objects",
    "fp": "/api/v1/fp",
    "sso": "/api/v1/sso",
    "conesearch": "/api/v1/conesearch",
    "tags_schema": "/api/v1/tags",
    "cutouts": "/api/v1/cutouts",
}

SECTION_PREFIX_MAP: dict[str, str] = {
    "LSST original fields (r:)": "r:",
    "Fink science module outputs (f:)": "f:",
    "LSST original cutouts (b:)": "b:",
    "Miriade ephemerides": "",
}


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    return data if isinstance(data, dict) else {}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, sort_keys=True)


def sync_schemas(
    cfg: dict[str, Any] | None = None,
    force: bool = False,
    schemas_dir: Path | None = None,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Fetch live Fink LSST tags, blocks, explore classes, and endpoint schemas."""
    cfg = cfg or load_config()
    out_dir = Path(schemas_dir or DEFAULT_SCHEMAS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "sync_meta.json"

    if not force and meta_path.exists():
        meta = _read_json(meta_path)
        synced_at = meta.get("synced_at_utc")
        if synced_at:
            try:
                age_hours = (
                    datetime.now(timezone.utc) - datetime.fromisoformat(synced_at)
                ).total_seconds() / 3600.0
                if age_hours < 12.0 and all((out_dir / f"{slug}.json").exists() for slug in SCHEMA_ENDPOINTS):
                    logger.info("Using cached Fink schemas (age %.1fh).", age_hours)
                    return meta
            except ValueError:
                pass

    api_cfg = cfg["api"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    timeout = int(api_cfg.get("timeout_seconds", 30))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.2))
    sess = session or build_retry_session(max_retries=int(api_cfg.get("max_retries", 3)))

    for name, path in [("tags", "/api/v1/tags"), ("blocks", "/api/v1/blocks"), ("explore", "/api/v1/explore")]:
        resp = sess.get(f"{base_url}{path}", timeout=timeout)
        resp.raise_for_status()
        _write_json(out_dir / f"{name}.json", resp.json())
        time.sleep(polite_sleep)

    ssoft_resp = sess.post(f"{base_url}/api/v1/ssoft", json={"schema": True}, timeout=timeout)
    ssoft_resp.raise_for_status()
    _write_json(out_dir / "ssoft_schema.json", ssoft_resp.json())
    time.sleep(polite_sleep)

    endpoint_counts: dict[str, int] = {}
    for slug, ep_path in SCHEMA_ENDPOINTS.items():
        resp = sess.post(f"{base_url}/api/v1/schema", json={"endpoint": ep_path}, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        _write_json(out_dir / f"{slug}.json", data)
        endpoint_counts[ep_path] = sum(len(v) for v in data.values() if isinstance(v, dict))
        time.sleep(polite_sleep)

    flags = discover_bad_pixel_flags(schemas_dir=out_dir)
    track_a_tags = discover_track_a_tags(cfg, schemas_dir=out_dir)
    track_b_tags = discover_track_b_tags(cfg, schemas_dir=out_dir)
    meta = {
        "synced_at_utc": datetime.now(timezone.utc).isoformat(),
        "fink_base_url": base_url,
        "endpoint_field_counts": endpoint_counts,
        "discovered_flags": flags,
        "track_a_tags": track_a_tags,
        "track_b_tags": track_b_tags,
    }
    _write_json(meta_path, meta)
    logger.info(
        "Synced Fink schemas (%d endpoints, %d Track A tags, %d hard pixel flags).",
        len(endpoint_counts),
        len(track_a_tags),
        len(flags["hard_pixel"]),
    )
    return meta


def load_endpoint_columns(endpoint_slug: str, schemas_dir: Path | None = None) -> set[str]:
    """Return the set of prefixed column names (e.g. 'r:psfFlux', 'f:clf_cats_class') for a cached endpoint."""
    out_dir = Path(schemas_dir or DEFAULT_SCHEMAS_DIR)
    schema = _read_json(out_dir / f"{endpoint_slug}.json")
    columns: set[str] = set()
    for section, fields in schema.items():
        if not isinstance(fields, dict):
            continue
        prefix = SECTION_PREFIX_MAP.get(section, "")
        for field_name in fields:
            columns.add(f"{prefix}{field_name}")
    return columns


def validate_columns(
    endpoint_slug: str,
    requested_cols: list[str] | str,
    schemas_dir: Path | None = None,
) -> list[str]:
    """Validate requested columns against the cached live schema, stripping unknown columns with a warning."""
    cols = (
        [c.strip() for c in requested_cols.split(",") if c.strip()]
        if isinstance(requested_cols, str)
        else [str(c).strip() for c in requested_cols if str(c).strip()]
    )
    valid = load_endpoint_columns(endpoint_slug, schemas_dir=schemas_dir)
    if not valid:
        logger.warning("No cached schema found for '%s'; passing requested columns unvalidated.", endpoint_slug)
        return cols

    kept: list[str] = []
    dropped: list[str] = []
    for col in cols:
        if col in valid:
            kept.append(col)
        else:
            dropped.append(col)
    if dropped:
        logger.warning("Dropped unknown %s columns not in live schema: %s", endpoint_slug, dropped)
    return kept


def discover_bad_pixel_flags(schemas_dir: Path | None = None) -> dict[str, list[str]]:
    """Dynamically discover injected-fake and bad-pixel/streak/glint flags from the live sources schema."""
    cols = load_endpoint_columns("sources", schemas_dir=schemas_dir)
    injected_defaults = [
        "r:pixelFlags_injected",
        "r:pixelFlags_injectedCenter",
        "r:pixelFlags_injected_template",
        "r:pixelFlags_injected_templateCenter",
    ]
    hard_defaults = [
        "r:pixelFlags_bad",
        "r:pixelFlags_suspectCenter",
        "r:pixelFlags_interpolated",
        "r:pixelFlags_interpolatedCenter",
        "r:pixelFlags_streak",
        "r:pixelFlags_streakCenter",
        "r:pixelFlags_saturated",
        "r:pixelFlags_saturatedCenter",
        "r:pixelFlags_crCenter",
        "r:pixelFlags_nodataCenter",
        "r:pixelFlags_offimage",
        "r:glint_trail",
        "r:psfFlux_flag",
        "r:psfFlux_flag_noGoodPixels",
        "r:trail_flag",
    ]
    if not cols:
        return {"injected": injected_defaults, "hard_pixel": hard_defaults}

    injected = sorted(c for c in cols if "injected" in c.lower())
    hard_tokens = (
        "pixelFlags_bad",
        "pixelFlags_suspectCenter",
        "pixelFlags_interpolated",
        "pixelFlags_streak",
        "pixelFlags_saturated",
        "pixelFlags_crCenter",
        "pixelFlags_nodataCenter",
        "pixelFlags_offimage",
        "glint_trail",
        "psfFlux_flag",
        "trail_flag",
    )
    hard_pixel = sorted(
        c
        for c in cols
        if any(tok in c for tok in hard_tokens) and c not in injected and not c.endswith("apertureTruncated")
    )
    for col in injected_defaults:
        if col in cols and col not in injected:
            injected.append(col)
    for col in hard_defaults:
        if col in cols and col not in hard_pixel:
            hard_pixel.append(col)
    return {"injected": sorted(set(injected)), "hard_pixel": sorted(set(hard_pixel))}


def discover_track_a_tags(cfg: dict[str, Any] | None = None, schemas_dir: Path | None = None) -> list[str]:
    """Return API-supported Fink tags relevant to Track A extragalactic/anomaly discovery."""
    cfg = cfg or load_config()
    out_dir = Path(schemas_dir or DEFAULT_SCHEMAS_DIR)
    tags = _read_json(out_dir / "tags.json")
    keywords = [k.lower() for k in cfg["discovery"].get("track_a_tag_keywords", [])]
    excluded = set(cfg["discovery"].get("track_a_excluded_tags", []))

    selected: list[str] = []
    for tag_name, info in sorted(tags.items()):
        if not isinstance(info, dict) or not info.get("API support"):
            continue
        if tag_name in excluded:
            continue
        haystack = f"{tag_name} {info.get('description', '')}".lower()
        if any(kw in haystack for kw in keywords):
            selected.append(tag_name)
    return selected


def discover_track_b_tags(cfg: dict[str, Any] | None = None, schemas_dir: Path | None = None) -> list[str]:
    """Return any API-supported Fink tags dedicated to Solar System Objects."""
    out_dir = Path(schemas_dir or DEFAULT_SCHEMAS_DIR)
    tags = _read_json(out_dir / "tags.json")
    keywords = ("sso", "solar_system", "solar system", "asteroid", "comet", "minor planet")
    selected: list[str] = []
    for tag_name, info in sorted(tags.items()):
        if not isinstance(info, dict) or not info.get("API support"):
            continue
        if tag_name == "faint_trails":
            continue
        haystack = f"{tag_name} {info.get('description', '')}".lower()
        if any(kw in haystack for kw in keywords):
            selected.append(tag_name)
    return selected


def main() -> None:
    setup_logging()
    cfg = load_config()
    meta = sync_schemas(cfg, force=True)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
