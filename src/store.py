"""Canonical SQLite ledger and delta-wakeup state management (data/rubin_watch.db)."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src import DEFAULT_DB_PATH

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    started_at TEXT NOT NULL,
    finished_at TEXT,
    lookback_hours REAL NOT NULL,
    deterministic_only INTEGER NOT NULL,
    status TEXT NOT NULL,
    total_track_a_raw INTEGER DEFAULT 0,
    total_track_a_dedup INTEGER DEFAULT 0,
    total_track_b_raw INTEGER DEFAULT 0,
    survivors_track_a INTEGER DEFAULT 0,
    survivors_track_b INTEGER DEFAULT 0,
    vetoed_count INTEGER DEFAULT 0,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    track TEXT NOT NULL,
    primary_id TEXT NOT NULL,
    latest_dia_source_id TEXT,
    ss_designation TEXT,
    ra REAL,
    dec REAL,
    first_mjd REAL,
    last_mjd REAL,
    last_mag_ab REAL,
    last_band TEXT,
    peak_mag_ab REAL,
    max_snr REAL,
    n_clean_detections INTEGER DEFAULT 0,
    n_distinct_nights INTEGER DEFAULT 0,
    tags_json TEXT,
    bands_json TEXT,
    priority_bucket TEXT,
    priority_score REAL DEFAULT 0.0,
    status TEXT NOT NULL,
    veto_reasons_json TEXT,
    watch_reasons_json TEXT,
    needs_agent_review INTEGER DEFAULT 0,
    delta_reasons_json TEXT,
    last_reviewed_run_id TEXT,
    last_reviewed_mag REAL,
    last_reviewed_bands_json TEXT,
    last_reviewed_tags_json TEXT,
    last_reviewed_nights INTEGER,
    last_reviewed_status TEXT,
    first_seen_run_id TEXT,
    last_seen_run_id TEXT,
    updated_at TEXT,
    photometry_json TEXT,
    crossmatch_json TEXT,
    cutout_metrics_json TEXT
);

CREATE INDEX IF NOT EXISTS idx_candidates_track_status ON candidates(track, status);
CREATE INDEX IF NOT EXISTS idx_candidates_priority ON candidates(priority_score DESC);

CREATE TABLE IF NOT EXISTS veto_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    track TEXT NOT NULL,
    primary_id TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    detail TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_veto_log_run ON veto_log(run_id);
CREATE INDEX IF NOT EXISTS idx_veto_log_reason ON veto_log(reason_code);

CREATE TABLE IF NOT EXISTS agent_reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    candidate_id TEXT NOT NULL,
    reviewer_role TEXT NOT NULL,
    model_name TEXT,
    verdict TEXT NOT NULL,
    confidence REAL,
    kill_reasons_json TEXT,
    physical_hypothesis TEXT,
    evidence_checks_json TEXT,
    contradictions_json TEXT,
    raw_json TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_agent_reviews_candidate ON agent_reviews(candidate_id, created_at DESC);

CREATE TABLE IF NOT EXISTS tns_sync_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    synced_at TEXT NOT NULL,
    total_rows INTEGER NOT NULL,
    deltas_applied INTEGER NOT NULL,
    base_last_modified TEXT
);

CREATE TABLE IF NOT EXISTS skybot_cache (
    cache_key TEXT PRIMARY KEY,
    query_epoch_jd REAL NOT NULL,
    ra REAL NOT NULL,
    dec REAL NOT NULL,
    radius_arcsec REAL NOT NULL,
    response_text TEXT NOT NULL,
    parsed_hits_json TEXT NOT NULL,
    fetched_at TEXT NOT NULL
);
"""

TERMINAL_MANUAL_STATUSES = {"REPORTED_TNS", "DISMISSED"}


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Open SQLite connection using DELETE journal mode so no -wal/-shm sidecars linger in Git."""
    path = Path(db_path or DEFAULT_DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), timeout=30.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=DELETE;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


def init_db(db_path: Path | str | None = None) -> sqlite3.Connection:
    """Initialize canonical tables and return an open connection."""
    conn = get_connection(db_path)
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    return conn


def start_run(
    conn: sqlite3.Connection,
    run_id: str,
    lookback_hours: float,
    deterministic_only: bool = True,
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO runs (
            run_id, started_at, lookback_hours, deterministic_only, status
        ) VALUES (?, ?, ?, ?, 'RUNNING')
        """,
        (run_id, utc_now_iso(), float(lookback_hours), 1 if deterministic_only else 0),
    )
    conn.commit()


def finish_run(
    conn: sqlite3.Connection,
    run_id: str,
    status: str,
    counts: dict[str, int] | None = None,
    notes: str = "",
) -> None:
    counts = counts or {}
    conn.execute(
        """
        UPDATE runs
        SET finished_at = ?,
            status = ?,
            total_track_a_raw = ?,
            total_track_a_dedup = ?,
            total_track_b_raw = ?,
            survivors_track_a = ?,
            survivors_track_b = ?,
            vetoed_count = ?,
            notes = ?
        WHERE run_id = ?
        """,
        (
            utc_now_iso(),
            status,
            int(counts.get("total_track_a_raw", 0)),
            int(counts.get("total_track_a_dedup", 0)),
            int(counts.get("total_track_b_raw", 0)),
            int(counts.get("survivors_track_a", 0)),
            int(counts.get("survivors_track_b", 0)),
            int(counts.get("vetoed_count", 0)),
            notes,
            run_id,
        ),
    )
    conn.commit()


def compute_delta_wakeup(
    existing_row: sqlite3.Row | dict[str, Any] | None,
    new_status: str,
    last_mag_ab: float | None,
    bands: list[str],
    tags: list[str],
    n_distinct_nights: int,
    min_mag_delta: float = 0.5,
) -> tuple[bool, list[str]]:
    """Decide whether a surviving candidate requires an adversarial agent wakeup."""
    if new_status in ("VETOED", *TERMINAL_MANUAL_STATUSES):
        return False, []

    if existing_row is None or not existing_row["last_reviewed_run_id"]:
        return True, ["NEW_CANDIDATE"]

    reasons: list[str] = []
    prev_mag = existing_row["last_reviewed_mag"]
    if prev_mag is not None and last_mag_ab is not None:
        if abs(float(last_mag_ab) - float(prev_mag)) >= min_mag_delta:
            reasons.append(f"MAG_DELTA>={min_mag_delta:.2f}")

    prev_bands = set(json.loads(existing_row["last_reviewed_bands_json"] or "[]"))
    if set(bands) - prev_bands:
        reasons.append("NEW_FILTER_BAND")

    prev_tags = set(json.loads(existing_row["last_reviewed_tags_json"] or "[]"))
    if set(tags) - prev_tags:
        reasons.append("NEW_ANOMALY_TAG")

    prev_status = existing_row["last_reviewed_status"]
    prev_nights = int(existing_row["last_reviewed_nights"] or 0)
    if prev_status == "WATCHING" and new_status == "NEW" and n_distinct_nights > prev_nights:
        reasons.append("WATCHING_CONFIRMED_NEW_NIGHT")
    elif prev_status == "WATCHING" and n_distinct_nights > prev_nights:
        reasons.append("NEW_NIGHT_ADDED")

    return bool(reasons), reasons


def upsert_candidate(
    conn: sqlite3.Connection,
    record: dict[str, Any],
    run_id: str,
    min_mag_delta: float = 0.5,
) -> dict[str, Any]:
    """Insert or update candidate while preserving manual states and delta-review history."""
    cid = str(record["candidate_id"])
    existing = conn.execute("SELECT * FROM candidates WHERE candidate_id = ?", (cid,)).fetchone()

    incoming_status = str(record["status"])
    if existing is not None and existing["status"] in TERMINAL_MANUAL_STATUSES:
        final_status = str(existing["status"])
    elif existing is not None and existing["last_reviewed_run_id"] and incoming_status == "NEW":
        # Previously reviewed surviving candidate remains active unless vetoed or escalated
        final_status = "NEW"
    else:
        final_status = incoming_status

    bands = sorted(set(str(b) for b in record.get("bands", []) if b))
    tags = sorted(set(str(t) for t in record.get("tags", []) if t))
    n_nights = int(record.get("n_distinct_nights", 0))
    last_mag = record.get("last_mag_ab")

    needs_review, delta_reasons = compute_delta_wakeup(
        existing_row=existing,
        new_status=final_status,
        last_mag_ab=last_mag,
        bands=bands,
        tags=tags,
        n_distinct_nights=n_nights,
        min_mag_delta=min_mag_delta,
    )

    first_seen = str(existing["first_seen_run_id"]) if existing and existing["first_seen_run_id"] else run_id
    now_iso = utc_now_iso()

    phot_payload = record.get("photometry", {})
    if final_status == "VETOED" and isinstance(phot_payload, dict):
        phot_payload = {
            k: v for k, v in phot_payload.items() if k not in ("detections", "forced_photometry")
        }

    conn.execute(
        """
        INSERT INTO candidates (
            candidate_id, track, primary_id, latest_dia_source_id, ss_designation,
            ra, dec, first_mjd, last_mjd, last_mag_ab, last_band, peak_mag_ab,
            max_snr, n_clean_detections, n_distinct_nights,
            tags_json, bands_json, priority_bucket, priority_score,
            status, veto_reasons_json, watch_reasons_json,
            needs_agent_review, delta_reasons_json,
            first_seen_run_id, last_seen_run_id, updated_at,
            photometry_json, crossmatch_json, cutout_metrics_json
        ) VALUES (
            ?, ?, ?, ?, ?,
            ?, ?, ?, ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?, ?, ?,
            ?, ?, ?,
            ?, ?,
            ?, ?, ?,
            ?, ?, ?
        )
        ON CONFLICT(candidate_id) DO UPDATE SET
            track = excluded.track,
            primary_id = excluded.primary_id,
            latest_dia_source_id = excluded.latest_dia_source_id,
            ss_designation = excluded.ss_designation,
            ra = excluded.ra,
            dec = excluded.dec,
            first_mjd = excluded.first_mjd,
            last_mjd = excluded.last_mjd,
            last_mag_ab = excluded.last_mag_ab,
            last_band = excluded.last_band,
            peak_mag_ab = excluded.peak_mag_ab,
            max_snr = excluded.max_snr,
            n_clean_detections = excluded.n_clean_detections,
            n_distinct_nights = excluded.n_distinct_nights,
            tags_json = excluded.tags_json,
            bands_json = excluded.bands_json,
            priority_bucket = excluded.priority_bucket,
            priority_score = excluded.priority_score,
            status = ?,
            veto_reasons_json = excluded.veto_reasons_json,
            watch_reasons_json = excluded.watch_reasons_json,
            needs_agent_review = ?,
            delta_reasons_json = ?,
            last_seen_run_id = excluded.last_seen_run_id,
            updated_at = excluded.updated_at,
            photometry_json = excluded.photometry_json,
            crossmatch_json = excluded.crossmatch_json,
            cutout_metrics_json = excluded.cutout_metrics_json
        """,
        (
            cid,
            str(record["track"]),
            str(record["primary_id"]),
            str(record.get("latest_dia_source_id") or ""),
            record.get("ss_designation"),
            record.get("ra"),
            record.get("dec"),
            record.get("first_mjd"),
            record.get("last_mjd"),
            last_mag,
            record.get("last_band"),
            record.get("peak_mag_ab"),
            record.get("max_snr"),
            int(record.get("n_clean_detections", 0)),
            n_nights,
            json.dumps(tags),
            json.dumps(bands),
            record.get("priority_bucket"),
            float(record.get("priority_score", 0.0)),
            final_status,
            json.dumps(record.get("veto_reasons", [])),
            json.dumps(record.get("watch_reasons", [])),
            1 if needs_review else 0,
            json.dumps(delta_reasons),
            first_seen,
            run_id,
            now_iso,
            json.dumps(phot_payload),
            json.dumps(record.get("crossmatch", {})),
            json.dumps(record.get("cutout_metrics", {})),
            # ON CONFLICT overrides for status / needs_agent_review / delta_reasons
            final_status,
            1 if needs_review else 0,
            json.dumps(delta_reasons),
        ),
    )
    return {
        "candidate_id": cid,
        "status": final_status,
        "needs_agent_review": needs_review,
        "delta_reasons": delta_reasons,
    }


def log_vetoes(
    conn: sqlite3.Connection,
    run_id: str,
    candidate_id: str,
    track: str,
    primary_id: str,
    vetoes: list[dict[str, str]],
) -> None:
    now_iso = utc_now_iso()
    for item in vetoes:
        conn.execute(
            """
            INSERT INTO veto_log (run_id, candidate_id, track, primary_id, reason_code, detail, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                run_id,
                str(candidate_id),
                str(track),
                str(primary_id),
                str(item["code"]),
                str(item.get("detail", "")),
                now_iso,
            ),
        )


def record_tns_sync(
    conn: sqlite3.Connection,
    total_rows: int,
    deltas_applied: int,
    base_last_modified: str | None,
) -> None:
    conn.execute(
        """
        INSERT INTO tns_sync_log (synced_at, total_rows, deltas_applied, base_last_modified)
        VALUES (?, ?, ?, ?)
        """,
        (utc_now_iso(), int(total_rows), int(deltas_applied), base_last_modified),
    )
    conn.commit()


def get_skybot_cache(conn: sqlite3.Connection, cache_key: str) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM skybot_cache WHERE cache_key = ?", (cache_key,)).fetchone()
    if row is None:
        return None
    return {
        "cache_key": row["cache_key"],
        "response_text": row["response_text"],
        "parsed_hits": json.loads(row["parsed_hits_json"]),
        "fetched_at": row["fetched_at"],
    }


def set_skybot_cache(
    conn: sqlite3.Connection,
    cache_key: str,
    query_epoch_jd: float,
    ra: float,
    dec: float,
    radius_arcsec: float,
    response_text: str,
    parsed_hits: list[dict[str, Any]],
) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO skybot_cache (
            cache_key, query_epoch_jd, ra, dec, radius_arcsec, response_text, parsed_hits_json, fetched_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            cache_key,
            float(query_epoch_jd),
            float(ra),
            float(dec),
            float(radius_arcsec),
            response_text,
            json.dumps(parsed_hits),
            utc_now_iso(),
        ),
    )
    conn.commit()


def record_agent_review(
    conn: sqlite3.Connection,
    run_id: str,
    candidate_id: str,
    reviewer_role: str,
    model_name: str,
    verdict_obj: dict[str, Any],
    contradictions: list[str],
) -> None:
    conn.execute(
        """
        INSERT INTO agent_reviews (
            run_id, candidate_id, reviewer_role, model_name, verdict, confidence,
            kill_reasons_json, physical_hypothesis, evidence_checks_json,
            contradictions_json, raw_json, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            run_id,
            candidate_id,
            reviewer_role,
            model_name,
            str(verdict_obj["verdict"]),
            float(verdict_obj["confidence"]),
            json.dumps(verdict_obj.get("kill_reasons", [])),
            str(verdict_obj.get("physical_hypothesis", "")),
            json.dumps(verdict_obj.get("evidence_checks", {})),
            json.dumps(contradictions),
            json.dumps(verdict_obj),
            utc_now_iso(),
        ),
    )
    conn.commit()


def mark_candidate_reviewed(conn: sqlite3.Connection, candidate_id: str, run_id: str) -> None:
    row = conn.execute("SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)).fetchone()
    if row is None:
        return
    conn.execute(
        """
        UPDATE candidates
        SET needs_agent_review = 0,
            delta_reasons_json = '[]',
            last_reviewed_run_id = ?,
            last_reviewed_mag = ?,
            last_reviewed_bands_json = ?,
            last_reviewed_tags_json = ?,
            last_reviewed_nights = ?,
            last_reviewed_status = ?,
            updated_at = ?
        WHERE candidate_id = ?
        """,
        (
            run_id,
            row["last_mag_ab"],
            row["bands_json"],
            row["tags_json"],
            row["n_distinct_nights"],
            row["status"],
            utc_now_iso(),
            candidate_id,
        ),
    )
    conn.commit()


def fetch_latest_run(conn: sqlite3.Connection, run_id: str | None = None) -> dict[str, Any] | None:
    if run_id:
        row = conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
    else:
        row = conn.execute("SELECT * FROM runs ORDER BY started_at DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def fetch_latest_tns_sync(conn: sqlite3.Connection) -> dict[str, Any] | None:
    row = conn.execute("SELECT * FROM tns_sync_log ORDER BY id DESC LIMIT 1").fetchone()
    return dict(row) if row else None


def fetch_surviving_candidates(
    conn: sqlite3.Connection,
    track: str | None = None,
    run_id: str | None = None,
    only_needs_review: bool = False,
) -> list[dict[str, Any]]:
    clauses = ["status IN ('NEW', 'WATCHING')"]
    params: list[Any] = []
    if track:
        clauses.append("track = ?")
        params.append(track)
    if run_id:
        clauses.append("last_seen_run_id = ?")
        params.append(run_id)
    if only_needs_review:
        clauses.append("needs_agent_review = 1")
    sql = f"SELECT * FROM candidates WHERE {' AND '.join(clauses)} ORDER BY priority_score DESC, max_snr DESC"
    rows = conn.execute(sql, params).fetchall()
    return [_hydrate_candidate_row(r) for r in rows]


def fetch_veto_summary(conn: sqlite3.Connection, run_id: str) -> list[dict[str, Any]]:
    rows = conn.execute(
        """
        SELECT track, reason_code, COUNT(*) AS cnt
        FROM veto_log
        WHERE run_id = ?
        GROUP BY track, reason_code
        ORDER BY cnt DESC, reason_code ASC
        """,
        (run_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def fetch_reviews_for_candidates(conn: sqlite3.Connection, candidate_ids: list[str]) -> dict[str, list[dict[str, Any]]]:
    if not candidate_ids:
        return {}
    placeholders = ",".join("?" for _ in candidate_ids)
    rows = conn.execute(
        f"SELECT * FROM agent_reviews WHERE candidate_id IN ({placeholders}) ORDER BY created_at DESC",
        candidate_ids,
    ).fetchall()
    out: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        item = dict(row)
        item["kill_reasons"] = json.loads(item.get("kill_reasons_json") or "[]")
        item["evidence_checks"] = json.loads(item.get("evidence_checks_json") or "{}")
        item["contradictions"] = json.loads(item.get("contradictions_json") or "[]")
        out.setdefault(item["candidate_id"], []).append(item)
    return out


def _hydrate_candidate_row(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["tags"] = json.loads(d.get("tags_json") or "[]")
    d["bands"] = json.loads(d.get("bands_json") or "[]")
    d["veto_reasons"] = json.loads(d.get("veto_reasons_json") or "[]")
    d["watch_reasons"] = json.loads(d.get("watch_reasons_json") or "[]")
    d["delta_reasons"] = json.loads(d.get("delta_reasons_json") or "[]")
    d["photometry"] = json.loads(d.get("photometry_json") or "{}")
    d["crossmatch"] = json.loads(d.get("crossmatch_json") or "{}")
    d["cutout_metrics"] = json.loads(d.get("cutout_metrics_json") or "{}")
    return d
