"""Zero-key local TNS public object catalog sync into data/tns_cache.db."""

from __future__ import annotations

import csv
import io
import logging
import math
import os
import sqlite3
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import requests

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import (
    DEFAULT_DB_PATH,
    DEFAULT_TNS_DB_PATH,
    build_retry_session,
    load_config,
    setup_logging,
)
from src.store import init_db, record_tns_sync

logger = logging.getLogger(__name__)

TNS_CACHE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tns_index (
    objid TEXT PRIMARY KEY,
    name_prefix TEXT,
    name TEXT,
    fullname TEXT,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    dec_bin INTEGER NOT NULL,
    type TEXT,
    redshift REAL,
    discoverydate TEXT,
    reporting_group TEXT,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_tns_dec_bin ON tns_index(dec_bin, dec, ra);

CREATE TABLE IF NOT EXISTS tns_meta (
    key TEXT PRIMARY KEY,
    value TEXT
);
"""


def _dec_bin(dec_deg: float) -> int:
    return int(math.floor(dec_deg * 60.0))


def angular_separation_arcsec(ra1_deg: float, dec1_deg: float, ra2_deg: float, dec2_deg: float) -> float:
    """Spherical Haversine angular separation in arcseconds."""
    ra1, dec1, ra2, dec2 = map(math.radians, (ra1_deg, dec1_deg, ra2_deg, dec2_deg))
    d_ra = ra2 - ra1
    d_dec = dec2 - dec1
    a = math.sin(d_dec / 2.0) ** 2 + math.cos(dec1) * math.cos(dec2) * math.sin(d_ra / 2.0) ** 2
    c = 2.0 * math.asin(min(1.0, math.sqrt(max(0.0, a))))
    return math.degrees(c) * 3600.0


def init_tns_cache_db(tns_db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open and initialize the separate local TNS cache SQLite database."""
    path = Path(tns_db_path or DEFAULT_TNS_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    conn.executescript(TNS_CACHE_SCHEMA_SQL)
    conn.commit()
    return conn


def _parse_tns_zip_rows(zip_bytes: bytes) -> list[tuple[Any, ...]]:
    """Parse TNS public CSV zip, skipping the leading timestamp line before the header."""
    now_iso = datetime.now(timezone.utc).isoformat()
    rows_out: list[tuple[Any, ...]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            return rows_out
        with zf.open(csv_names[0], "r") as raw_fh:
            text_fh = io.TextIOWrapper(raw_fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.reader(text_fh)
            header: list[str] | None = None
            for row in reader:
                if not row:
                    continue
                lowered = [c.strip().lower() for c in row]
                if "objid" in lowered and ("declination" in lowered or "dec" in lowered):
                    header = lowered
                    break
            if header is None:
                logger.debug("TNS CSV zip has no data header row (likely empty hourly delta).")
                return rows_out

            idx = {name: i for i, name in enumerate(header)}
            dec_col = "declination" if "declination" in idx else "dec"
            for row in reader:
                if len(row) < len(header):
                    continue
                try:
                    objid = row[idx["objid"]].strip()
                    ra = float(row[idx["ra"]])
                    dec = float(row[idx[dec_col]])
                except (KeyError, ValueError):
                    continue
                if not objid:
                    continue
                prefix = row[idx["name_prefix"]].strip() if "name_prefix" in idx else ""
                name = row[idx["name"]].strip() if "name" in idx else ""
                fullname = f"{prefix} {name}".strip()
                obj_type = row[idx["type"]].strip() if "type" in idx else ""
                z_raw = row[idx["redshift"]].strip() if "redshift" in idx else ""
                try:
                    redshift = float(z_raw) if z_raw else None
                except ValueError:
                    redshift = None
                disc_date = row[idx["discoverydate"]].strip() if "discoverydate" in idx else ""
                rep_group = row[idx["reporting_group"]].strip() if "reporting_group" in idx else ""
                rows_out.append(
                    (
                        objid,
                        prefix,
                        name,
                        fullname,
                        ra,
                        dec,
                        _dec_bin(dec),
                        obj_type,
                        redshift,
                        disc_date,
                        rep_group,
                        now_iso,
                    )
                )
    return rows_out


def load_tns_zip_into_db(conn: sqlite3.Connection, zip_bytes: bytes, replace_all: bool = False) -> int:
    """Ingest parsed TNS rows into data/tns_cache.db."""
    rows = _parse_tns_zip_rows(zip_bytes)
    if not rows:
        return 0
    with conn:
        if replace_all:
            conn.execute("DELETE FROM tns_index")
        conn.executemany(
            """
            INSERT OR REPLACE INTO tns_index (
                objid, name_prefix, name, fullname, ra, dec, dec_bin,
                type, redshift, discoverydate, reporting_group, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
    return len(rows)


def _parse_http_datetime(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        dt = parsedate_to_datetime(value)
        return dt if dt.tzinfo is not None else dt.replace(tzinfo=timezone.utc)
    except (TypeError, ValueError):
        return None


def sync_tns_catalog(
    cfg: dict[str, Any] | None = None,
    tns_db_path: Path | str | None = None,
    watch_db_path: Path | str | None = None,
    force_full: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download public TNS staged CSV and hourly deltas into data/tns_cache.db."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    base_url = api_cfg["tns_base_url"].rstrip("/")
    timeout = int(api_cfg.get("timeout_seconds", 30))
    dl_timeout = int(api_cfg.get("tns_download_timeout_seconds", 120))
    user_agent = os.environ.get("TNS_USER_AGENT") or api_cfg["tns_user_agent"]
    headers = {"User-Agent": user_agent}
    sess = session or build_retry_session(
        max_retries=int(api_cfg.get("max_retries", 3)),
        user_agent=user_agent,
    )

    tns_conn = init_tns_cache_db(tns_db_path)
    degraded_error: str | None = None
    deltas_applied = 0
    delta_rows_total = 0
    base_lm: str | None = None
    try:
        meta_rows = {
            r["key"]: r["value"] for r in tns_conn.execute("SELECT key, value FROM tns_meta").fetchall()
        }
        existing_count = int(tns_conn.execute("SELECT COUNT(*) FROM tns_index").fetchone()[0])

        base_zip_url = f"{base_url}/tns_public_objects.csv.zip"
        try:
            head_resp = sess.head(base_zip_url, headers=headers, timeout=timeout)
            base_lm = head_resp.headers.get("Last-Modified") if head_resp.status_code == 200 else None
        except requests.RequestException as exc:
            logger.warning("TNS HEAD check failed (%s); attempting GET.", exc)
            base_lm = None

        need_full = force_full or existing_count == 0 or (base_lm and base_lm != meta_rows.get("base_last_modified"))
        if need_full:
            logger.info("Downloading TNS public base archive (%s)...", base_zip_url)
            try:
                resp = sess.get(base_zip_url, headers=headers, timeout=dl_timeout)
                resp.raise_for_status()
                loaded = load_tns_zip_into_db(tns_conn, resp.content, replace_all=True)
                base_lm = resp.headers.get("Last-Modified") or base_lm
                with tns_conn:
                    tns_conn.execute(
                        "INSERT OR REPLACE INTO tns_meta (key, value) VALUES ('base_last_modified', ?)",
                        (base_lm or "",),
                    )
                logger.info("Loaded %d objects from TNS base archive.", loaded)
            except requests.RequestException as exc:
                degraded_error = str(exc)
                logger.warning(
                    "TNS public CSV sync unavailable (%s); continuing with %d cached rows + Fink live TNS resolver.",
                    degraded_error,
                    existing_count,
                )
        else:
            logger.info("TNS base archive unchanged (%s, %d rows).", base_lm, existing_count)

        if degraded_error is None:
            base_dt = _parse_http_datetime(base_lm) or (datetime.now(timezone.utc) - timedelta(hours=24))
            for hour in range(24):
                delta_url = f"{base_url}/tns_public_objects_{hour:02d}.csv.zip"
                try:
                    d_head = sess.head(delta_url, headers=headers, timeout=timeout)
                except requests.RequestException:
                    continue
                if d_head.status_code != 200:
                    continue
                d_lm = d_head.headers.get("Last-Modified")
                d_dt = _parse_http_datetime(d_lm)
                if d_dt is not None and d_dt < base_dt:
                    continue
                prev_lm = meta_rows.get(f"delta_{hour:02d}_lm")
                if prev_lm and d_lm and prev_lm == d_lm and not need_full:
                    continue

                try:
                    d_resp = sess.get(delta_url, headers=headers, timeout=timeout)
                except requests.RequestException:
                    continue
                if d_resp.status_code == 200 and d_resp.content:
                    n_delta = load_tns_zip_into_db(tns_conn, d_resp.content, replace_all=False)
                    deltas_applied += 1
                    delta_rows_total += n_delta
                    with tns_conn:
                        tns_conn.execute(
                            "INSERT OR REPLACE INTO tns_meta (key, value) VALUES (?, ?)",
                            (f"delta_{hour:02d}_lm", d_lm or datetime.now(timezone.utc).isoformat()),
                        )

        total_rows = int(tns_conn.execute("SELECT COUNT(*) FROM tns_index").fetchone()[0])
    finally:
        tns_conn.close()

    watch_conn = init_db(watch_db_path or DEFAULT_DB_PATH)
    try:
        record_tns_sync(watch_conn, total_rows=total_rows, deltas_applied=deltas_applied, base_last_modified=base_lm)
    finally:
        watch_conn.close()

    if degraded_error is None:
        logger.info("TNS sync complete: %d total objects, %d hourly deltas (%d rows).", total_rows, deltas_applied, delta_rows_total)
    return {
        "total_rows": total_rows,
        "deltas_applied": deltas_applied,
        "delta_rows_total": delta_rows_total,
        "base_last_modified": base_lm,
        "degraded": degraded_error is not None,
        "error": degraded_error,
    }


def cone_match_tns(
    tns_db_path: Path | str | None,
    ra: float,
    dec: float,
    radius_arcsec: float = 3.0,
) -> dict[str, Any] | None:
    """Millisecond SQLite cone match against local TNS catalog within radius_arcsec."""
    path = Path(tns_db_path or DEFAULT_TNS_DB_PATH)
    if not path.exists():
        return None
    bin_min = _dec_bin(dec - (radius_arcsec / 3600.0) - 0.02)
    bin_max = _dec_bin(dec + (radius_arcsec / 3600.0) + 0.02)
    dec_tol = radius_arcsec / 3600.0 + 0.001
    cos_dec = max(0.05, math.cos(math.radians(dec)))
    ra_tol = (radius_arcsec / 3600.0) / cos_dec + 0.002

    conn = sqlite3.connect(str(path), timeout=15.0)
    conn.row_factory = sqlite3.Row
    try:
        rows = conn.execute(
            """
            SELECT objid, name_prefix, name, fullname, ra, dec, type, redshift, discoverydate, reporting_group
            FROM tns_index
            WHERE dec_bin BETWEEN ? AND ?
              AND dec BETWEEN ? AND ?
            """,
            (bin_min, bin_max, dec - dec_tol, dec + dec_tol),
        ).fetchall()
    finally:
        conn.close()

    best: dict[str, Any] | None = None
    best_sep = radius_arcsec + 1e-6
    for row in rows:
        dra = abs((float(row["ra"]) - ra + 180.0) % 360.0 - 180.0)
        if dra > ra_tol:
            continue
        sep = angular_separation_arcsec(ra, dec, float(row["ra"]), float(row["dec"]))
        if sep <= radius_arcsec and sep < best_sep:
            best_sep = sep
            best = dict(row)
            best["separation_arcsec"] = round(sep, 3)
    return best


def main() -> None:
    setup_logging()
    cfg = load_config()
    sync_tns_catalog(cfg)


if __name__ == "__main__":
    main()
