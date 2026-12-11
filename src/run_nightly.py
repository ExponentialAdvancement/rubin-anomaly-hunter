"""End-to-end deterministic nightly entrypoint for rubin-anomaly-hunter."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import (
    DEFAULT_DB_PATH,
    DEFAULT_REPORTS_DIR,
    DEFAULT_SCHEMAS_DIR,
    DEFAULT_TNS_DB_PATH,
    PROJECT_ROOT,
    build_retry_session,
    load_config,
    setup_logging,
)
from src.agent_triage import prepare_agent_bundles
from src.build_digest import build_digest
from src.ingest_fink import ingest_track_a, ingest_track_b
from src.schema_sync import sync_schemas
from src.store import finish_run, init_db, log_vetoes, start_run, upsert_candidate
from src.sync_tns import sync_tns_catalog
from src.veto_auditor import audit_candidates

logger = logging.getLogger(__name__)


def run_pipeline(
    hours: float | None = None,
    deterministic_only: bool = True,
    skip_tns_sync: bool = False,
    force_schema_sync: bool = False,
    prepare_bundles: bool = False,
    date_override: str | None = None,
    cfg: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
    tns_db_path: Path | str | None = None,
    schemas_dir: Path | str | None = None,
    reports_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Execute the full deterministic discovery, veto, ledger, and reporting pipeline."""
    cfg = cfg or load_config()
    lookback = float(hours if hours is not None else cfg["discovery"].get("default_lookback_hours", 24))
    now_utc = datetime.now(timezone.utc)
    date_str = date_override or now_utc.strftime("%Y-%m-%d")
    run_id = now_utc.strftime("run_%Y%m%dT%H%M%SZ")

    db = Path(db_path or DEFAULT_DB_PATH)
    tns_db = Path(tns_db_path or DEFAULT_TNS_DB_PATH)
    s_dir = Path(schemas_dir or DEFAULT_SCHEMAS_DIR)
    r_dir = Path(reports_dir or DEFAULT_REPORTS_DIR)

    session = build_retry_session(
        max_retries=int(cfg["api"].get("max_retries", 3)),
    )

    conn = init_db(db)
    start_run(conn, run_id=run_id, lookback_hours=lookback, deterministic_only=deterministic_only)
    counts: dict[str, int] = {
        "total_track_a_raw": 0,
        "total_track_a_dedup": 0,
        "total_track_b_raw": 0,
        "survivors_track_a": 0,
        "survivors_track_b": 0,
        "vetoed_count": 0,
    }
    timings: dict[str, float] = {}
    t_total_start = time.monotonic()
    try:
        # 1. Dynamic schema sync
        t0 = time.monotonic()
        sync_schemas(cfg, force=force_schema_sync, schemas_dir=s_dir, session=session)
        timings["schema_sync_s"] = round(time.monotonic() - t0, 2)

        # 2. Zero-key TNS catalog sync into separate data/tns_cache.db (gracefully degrade on cloud 403/network errors)
        t0 = time.monotonic()
        if not skip_tns_sync:
            try:
                tns_res = sync_tns_catalog(cfg, tns_db_path=tns_db, watch_db_path=db, session=session)
                if tns_res.get("degraded"):
                    logger.warning("Proceeding with Fink live TNS resolver after TNS CSV sync degradation.")
            except Exception as exc:
                logger.warning("TNS catalog sync failed (%s); continuing with Fink live TNS resolver.", exc)
        else:
            logger.info("Skipping TNS sync (--skip-tns-sync).")
        timings["tns_sync_s"] = round(time.monotonic() - t0, 2)

        # 3. Track A + Track B ingestion
        t0 = time.monotonic()
        res_a = ingest_track_a(cfg, lookback_hours=lookback, schemas_dir=s_dir, session=session, now_utc=now_utc)
        timings["ingest_a_s"] = round(time.monotonic() - t0, 2)

        t0 = time.monotonic()
        res_b = ingest_track_b(cfg, lookback_hours=lookback, schemas_dir=s_dir, session=session, now_utc=now_utc)
        timings["ingest_b_s"] = round(time.monotonic() - t0, 2)
        counts["total_track_a_raw"] = int(res_a.get("total_raw", 0))
        counts["total_track_a_dedup"] = int(res_a.get("total_dedup", 0))
        counts["total_track_b_raw"] = int(res_b.get("total_raw", 0))

        all_candidates = list(res_a.get("candidates", [])) + list(res_b.get("candidates", []))
        if not all_candidates:
            logger.info("Zero candidates returned in %.1fh window (observatory standby/weather).", lookback)

        # 4. Deterministic hostile veto gate + Stage 2 SkyBoT/resolver/cutout dipole checks
        t0 = time.monotonic()
        audit_res = audit_candidates(
            all_candidates,
            cfg=cfg,
            conn=conn,
            tns_db_path=tns_db,
            session=session,
            fetch_visuals=True,
        )
        timings["audit_s"] = round(time.monotonic() - t0, 2)
        timings.update(audit_res.get("timings", {}))

        # 5. Store canonical state + delta-wakeup flags + explicit veto_log
        t0 = time.monotonic()
        min_mag_delta = float(cfg["delta_wakeup"].get("min_mag_delta", 0.5))
        for cand in audit_res["candidates"]:
            up_res = upsert_candidate(conn, cand, run_id=run_id, min_mag_delta=min_mag_delta)
            if cand["status"] == "VETOED":
                counts["vetoed_count"] += 1
                log_vetoes(conn, run_id, cand["candidate_id"], cand["track"], cand["primary_id"], cand["veto_reasons"])
            elif cand["track"] == "A" and up_res["status"] in ("NEW", "WATCHING"):
                counts["survivors_track_a"] += 1
            elif cand["track"] == "B" and up_res["status"] in ("NEW", "WATCHING"):
                counts["survivors_track_b"] += 1
        conn.commit()
        timings["db_store_s"] = round(time.monotonic() - t0, 2)

        # 6. Build standalone HTML morning dashboard + PNG assets exclusively from rubin_watch.db
        t0 = time.monotonic()
        finish_run(
            conn,
            run_id=run_id,
            status="COMPLETED",
            counts=counts,
            notes=f"tags={','.join(res_a.get('tags_queried', []))}",
        )
        digest_info = build_digest(
            conn,
            cfg=cfg,
            run_id=run_id,
            report_date=date_str,
            visuals_by_cid=audit_res["visuals"],
            reports_dir=r_dir,
        )
        timings["build_digest_s"] = round(time.monotonic() - t0, 2)
        timings["total_s"] = round(time.monotonic() - t_total_start, 2)

        timing_str = ", ".join(f"{k}={v}s" for k, v in timings.items())
        finish_run(
            conn,
            run_id=run_id,
            status="COMPLETED",
            counts=counts,
            notes=f"tags={','.join(res_a.get('tags_queried', []))} | {timing_str}",
        )
        logger.info("Phase timings: %s", timing_str)

        # 7. Optional zero-token bundle prep for later manual Hydrogen High review
        bundle_manifest = None
        if prepare_bundles or not deterministic_only:
            bundle_manifest = prepare_agent_bundles(conn, cfg=cfg, run_id=run_id)
            if not deterministic_only:
                logger.info(
                    "LLM calls are strictly manual via agent_triage.py; prepared %d finalist bundles without invoking LLMs.",
                    bundle_manifest["prepared_count"],
                )

        return {
            "run_id": run_id,
            "date": date_str,
            "counts": counts,
            "timings": timings,
            "digest": digest_info,
            "bundles": bundle_manifest,
        }
    except Exception as exc:
        logger.exception("Nightly run %s failed: %s", run_id, exc)
        finish_run(conn, run_id=run_id, status="FAILED", counts=counts, notes=str(exc)[:400])
        raise
    finally:
        conn.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run rubin-anomaly-hunter nightly deterministic pipeline.")
    parser.add_argument(
        "--deterministic-only",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Default True: 100%% plain Python, zero LLM/agent calls.",
    )
    parser.add_argument("--hours", type=float, default=None, help="Lookback window in hours (default from thresholds.yaml).")
    parser.add_argument("--skip-tns-sync", action="store_true", help="Skip downloading public TNS catalog.")
    parser.add_argument("--force-schema-sync", action="store_true", help="Force refresh of cached Fink schemas.")
    parser.add_argument("--prepare-agent-bundles", action="store_true", help="Also stage JSON/PNG packets (no LLM calls).")
    parser.add_argument("--date-override", default=None, help="Override YYYY-MM-DD report filename date.")
    parser.add_argument("--db-path", default=None, help="Optional override path for rubin_watch.db.")
    parser.add_argument("--reports-dir", default=None, help="Optional override directory for HTML/PNG reports.")
    args = parser.parse_args()

    cfg = load_config()
    date_tag = args.date_override or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    setup_logging(log_file=PROJECT_ROOT / "logs" / f"rubin_watch_{date_tag}.log")

    summary = run_pipeline(
        hours=args.hours,
        deterministic_only=args.deterministic_only,
        skip_tns_sync=args.skip_tns_sync,
        force_schema_sync=args.force_schema_sync,
        prepare_bundles=args.prepare_agent_bundles,
        date_override=args.date_override,
        cfg=cfg,
        db_path=args.db_path,
        reports_dir=args.reports_dir,
    )
    logger.info("Pipeline completed: %s", summary)


if __name__ == "__main__":
    main()
