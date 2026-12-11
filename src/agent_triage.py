"""Manual-only adversarial agent triage layer (Hydrogen High skeptics + Neon X High orchestrator).

NEVER invoked automatically by scheduled runs (--deterministic-only).
Enforces circuit breakers: max_agent_candidates (default 8) and llm_max_retries=0.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sqlite3
import sys
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import DEFAULT_DB_PATH, PROJECT_ROOT, load_config, setup_logging
from src.store import (
    fetch_latest_run,
    fetch_reviews_for_candidates,
    fetch_surviving_candidates,
    init_db,
    mark_candidate_reviewed,
    record_agent_review,
)

logger = logging.getLogger(__name__)

VALID_VERDICTS = {"KEEP", "WATCH", "REJECT"}


def safe_filename_id(candidate_id: str) -> str:
    """Convert candidate_id like 'A:171194008855904310' into a filesystem-safe token."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", candidate_id)


def _render_skeptic_prompt(packet: dict[str, Any]) -> str:
    return f"""# Hostile Skeptic Review: `{packet['candidate_id']}` (Track {packet['track']})

You are an isolated **Hydrogen High** adversarial astronomer. Your SOLE job is to try to **disqualify** this candidate using the quantitative packet and attached cutout/lightcurve images (`cutout_panel.png`, `lightcurve.png`).

## Hard Rules
1. Do NOT invent or extrapolate numbers. Cite ONLY values present in `candidate_packet.json` or directly visible in the PNGs.
2. Check for subtle subtraction dipoles, masked bad pixels, stellar/AGN/QSO contamination, single-night coincidence, or pre-discovery historical activity in forced photometry.
3. For Track B Solar System Objects, check whether `extendedness > 0.5` is simply orbital trailing (`expected_trail_arcsec`) rather than a genuine cometary coma/outburst.
4. Reply ONLY with a single valid JSON object matching this exact schema (no markdown commentary outside JSON):

```json
{{
  "candidate_id": "{packet['candidate_id']}",
  "verdict": "KEEP | WATCH | REJECT",
  "confidence": 0.85,
  "kill_reasons": ["concise reason or empty list if KEEP"],
  "physical_hypothesis": "brief grounded astrophysical interpretation",
  "evidence_checks": {{
    "cutout_clean": true,
    "host_plausible": true,
    "lightcurve_consistent": true,
    "archive_clear": true
  }}
}}
```
"""


def prepare_agent_bundles(
    conn: sqlite3.Connection,
    cfg: dict[str, Any] | None = None,
    run_id: str | None = None,
    all_survivors: bool = False,
    bundles_root: Path | None = None,
) -> dict[str, Any]:
    """Prepare isolated finalist bundles capped by max_agent_candidates (zero LLM calls)."""
    cfg = cfg or load_config()
    cb = cfg["agent_circuit_breakers"]
    max_candidates = int(cb.get("max_agent_candidates", 8))

    run_row = fetch_latest_run(conn, run_id=run_id)
    target_run_id = run_row["run_id"] if run_row else (run_id or "manual")

    survivors = fetch_surviving_candidates(
        conn,
        only_needs_review=not all_survivors,
    )
    selected = survivors[:max_candidates]
    out_root = Path(bundles_root or (PROJECT_ROOT / "data" / "agent_bundles" / target_run_id))
    out_root.mkdir(parents=True, exist_ok=True)

    prepared_ids: list[str] = []
    for cand in selected:
        cid = cand["candidate_id"]
        safe_id = safe_filename_id(cid)
        cdir = out_root / safe_id
        cdir.mkdir(parents=True, exist_ok=True)

        phot = cand.get("photometry", {})
        packet = {
            "run_id": target_run_id,
            "candidate_id": cid,
            "track": cand["track"],
            "primary_id": cand["primary_id"],
            "latest_dia_source_id": cand["latest_dia_source_id"],
            "ss_designation": cand["ss_designation"],
            "status": cand["status"],
            "priority_bucket": cand["priority_bucket"],
            "priority_score": cand["priority_score"],
            "ra": cand["ra"],
            "dec": cand["dec"],
            "first_mjd": cand["first_mjd"],
            "last_mjd": cand["last_mjd"],
            "last_mag_ab": cand["last_mag_ab"],
            "last_band": cand["last_band"],
            "peak_mag_ab": cand["peak_mag_ab"],
            "max_snr": cand["max_snr"],
            "n_clean_detections": cand["n_clean_detections"],
            "n_distinct_nights": cand["n_distinct_nights"],
            "tags": cand["tags"],
            "bands": cand["bands"],
            "watch_reasons": cand["watch_reasons"],
            "delta_reasons": cand["delta_reasons"],
            "photometry_summary": {
                k: v
                for k, v in phot.items()
                if k not in ("detections", "forced_photometry")
            },
            "recent_detections": (phot.get("detections") or [])[-12:],
            "crossmatch": cand.get("crossmatch", {}),
            "cutout_metrics": cand.get("cutout_metrics", {}),
        }
        (cdir / "candidate_packet.json").write_text(json.dumps(packet, indent=2), encoding="utf-8")
        (cdir / "skeptic_prompt.md").write_text(_render_skeptic_prompt(packet), encoding="utf-8")

        cm = cand.get("cutout_metrics", {})
        for key, dst_name in [("panel_path", "cutout_panel.png"), ("lc_path", "lightcurve.png")]:
            rel = cm.get(key)
            if rel:
                src_path = PROJECT_ROOT / "reports" / rel
                if src_path.exists():
                    shutil.copy2(src_path, cdir / dst_name)
        prepared_ids.append(cid)

    manifest = {
        "run_id": target_run_id,
        "max_agent_candidates": max_candidates,
        "llm_max_retries": int(cb.get("llm_max_retries", 0)),
        "total_eligible_survivors": len(survivors),
        "prepared_count": len(prepared_ids),
        "candidate_ids": prepared_ids,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    logger.info("Prepared %d/%d finalist bundles in %s (cap=%d).", len(prepared_ids), len(survivors), out_root, max_candidates)
    return manifest


def validate_verdict_schema(payload: Any) -> dict[str, Any]:
    """Strictly validate a skeptic/orchestrator JSON verdict with zero retries."""
    if not isinstance(payload, dict):
        raise ValueError("Verdict payload must be a JSON object.")
    required = {"candidate_id", "verdict", "confidence", "kill_reasons", "physical_hypothesis"}
    missing = required - set(payload.keys())
    if missing:
        raise ValueError(f"Verdict missing required keys: {sorted(missing)}")

    verdict = str(payload["verdict"]).strip().upper()
    if verdict not in VALID_VERDICTS:
        raise ValueError(f"Invalid verdict '{verdict}'; expected one of {sorted(VALID_VERDICTS)}.")

    conf = float(payload["confidence"])
    if not (0.0 <= conf <= 1.0):
        raise ValueError(f"Confidence {conf} out of [0.0, 1.0].")

    if not isinstance(payload["kill_reasons"], list):
        raise ValueError("kill_reasons must be a JSON list of strings.")

    out = dict(payload)
    out["candidate_id"] = str(payload["candidate_id"])
    out["verdict"] = verdict
    out["confidence"] = conf
    out["kill_reasons"] = [str(r) for r in payload["kill_reasons"]]
    out["physical_hypothesis"] = str(payload["physical_hypothesis"])
    out["evidence_checks"] = payload.get("evidence_checks") if isinstance(payload.get("evidence_checks"), dict) else {}
    return out


def detect_contradictions(verdict_obj: dict[str, Any], candidate_row: dict[str, Any]) -> list[str]:
    """Compare agent verdict/prose against canonical SQLite metrics to catch contradictions."""
    contradictions: list[str] = []
    verdict = verdict_obj["verdict"]
    kill_reasons = verdict_obj.get("kill_reasons", [])
    checks = verdict_obj.get("evidence_checks", {})
    status = candidate_row.get("status")
    n_nights = int(candidate_row.get("n_distinct_nights") or 0)
    cm = candidate_row.get("cutout_metrics") or {}
    dipole = cm.get("dipole") or {}

    if verdict == "KEEP" and (status == "WATCHING" or (candidate_row.get("track") == "A" and n_nights < 2)):
        contradictions.append(
            f"Verdict KEEP contradicts single-night/WATCHING status (status={status}, nights={n_nights})."
        )
    if verdict == "KEEP" and dipole.get("is_dipole"):
        contradictions.append("Verdict KEEP contradicts cutout dipole detector (is_dipole=True).")
    if verdict == "KEEP" and checks.get("cutout_clean") is False:
        contradictions.append("Verdict KEEP contradicts evidence_checks.cutout_clean=False.")
    if verdict == "KEEP" and kill_reasons:
        contradictions.append(f"Verdict KEEP provided non-empty kill_reasons: {kill_reasons}")
    if verdict == "REJECT" and not kill_reasons:
        contradictions.append("Verdict REJECT has empty kill_reasons.")

    # Check explicit AB magnitudes cited in hypothesis/kill_reasons against all stored detections & FP limits
    text_blob = f"{verdict_obj.get('physical_hypothesis', '')} {' '.join(kill_reasons)}"
    cited_mags = [float(m) for m in re.findall(r"(?<!\d)(\d{2}\.\d{1,2})\s*mag\b", text_blob, flags=re.IGNORECASE)]
    ref_mags: list[float] = [
        float(x) for x in (candidate_row.get("last_mag_ab"), candidate_row.get("peak_mag_ab")) if x is not None
    ]
    phot = candidate_row.get("photometry") or {}
    for row in (phot.get("detections") or []) + (phot.get("forced_photometry") or []):
        for key in ("mag_ab", "limit_3sig", "limit_5sig"):
            val = row.get(key)
            if val is not None:
                ref_mags.append(float(val))
    last_nd = phot.get("last_non_detection") or {}
    for key in ("limit_3sig", "limit_5sig"):
        if last_nd.get(key) is not None:
            ref_mags.append(float(last_nd[key]))

    if cited_mags and ref_mags:
        for cmag in cited_mags:
            if min(abs(cmag - rmag) for rmag in ref_mags) > 1.0:
                contradictions.append(
                    f"Cited magnitude {cmag:.2f} mag differs by >1.0 mag from DB values."
                )
    return contradictions


def ingest_verdict_files(
    conn: sqlite3.Connection,
    input_path: Path | str,
    reviewer_role: str = "skeptic_subagent",
    model_name: str = "Hydrogen High",
    run_id: str | None = None,
) -> list[dict[str, Any]]:
    """Strictly parse, contradiction-check, and store agent JSON verdicts into rubin_watch.db."""
    path = Path(input_path)
    files = sorted(path.rglob("*.json")) if path.is_dir() else [path]
    run_row = fetch_latest_run(conn, run_id=run_id)
    target_run_id = run_row["run_id"] if run_row else (run_id or "manual")

    survivors = {
        c["candidate_id"]: c
        for c in fetch_surviving_candidates(conn)
    }
    ingested: list[dict[str, Any]] = []

    for fpath in files:
        if fpath.name in ("candidate_packet.json", "manifest.json", "orchestrator_brief.json"):
            continue
        raw_obj = json.loads(fpath.read_text(encoding="utf-8"))
        items = raw_obj if isinstance(raw_obj, list) else [raw_obj]
        for item in items:
            verdict_obj = validate_verdict_schema(item)
            cid = verdict_obj["candidate_id"]
            cand_row = survivors.get(cid)
            if cand_row is None:
                row = conn.execute("SELECT * FROM candidates WHERE candidate_id = ?", (cid,)).fetchone()
                if row is None:
                    raise ValueError(f"Verdict references unknown candidate_id '{cid}' not in rubin_watch.db.")
                from src.store import _hydrate_candidate_row

                cand_row = _hydrate_candidate_row(row)

            contradictions = detect_contradictions(verdict_obj, cand_row)
            record_agent_review(
                conn=conn,
                run_id=target_run_id,
                candidate_id=cid,
                reviewer_role=reviewer_role,
                model_name=model_name,
                verdict_obj=verdict_obj,
                contradictions=contradictions,
            )
            mark_candidate_reviewed(conn, cid, target_run_id)
            ingested.append(
                {
                    "candidate_id": cid,
                    "verdict": verdict_obj["verdict"],
                    "confidence": verdict_obj["confidence"],
                    "contradictions": contradictions,
                }
            )
    return ingested


def build_orchestrator_packet(
    conn: sqlite3.Connection,
    run_id: str | None = None,
    bundles_root: Path | None = None,
) -> Path:
    """Create orchestrator_brief.json summarizing finalist metrics, skeptic verdicts, and contradictions."""
    run_row = fetch_latest_run(conn, run_id=run_id)
    target_run_id = run_row["run_id"] if run_row else (run_id or "manual")
    survivors = fetch_surviving_candidates(conn)
    reviews_map = fetch_reviews_for_candidates(conn, [c["candidate_id"] for c in survivors])

    entries = []
    for cand in survivors:
        cid = cand["candidate_id"]
        entries.append(
            {
                "candidate_id": cid,
                "track": cand["track"],
                "status": cand["status"],
                "priority_bucket": cand["priority_bucket"],
                "priority_score": cand["priority_score"],
                "last_mag_ab": cand["last_mag_ab"],
                "peak_mag_ab": cand["peak_mag_ab"],
                "max_snr": cand["max_snr"],
                "n_distinct_nights": cand["n_distinct_nights"],
                "watch_reasons": cand["watch_reasons"],
                "skeptic_reviews": reviews_map.get(cid, []),
            }
        )

    out_dir = Path(bundles_root or (PROJECT_ROOT / "data" / "agent_bundles" / target_run_id))
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "orchestrator_brief.json"
    out_path.write_text(json.dumps({"run_id": target_run_id, "candidates": entries}, indent=2), encoding="utf-8")
    return out_path


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Manual adversarial agent triage helper (zero auto-LLM).")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_prep = sub.add_parser("prepare", help="Prepare isolated candidate packets (capped at max_agent_candidates).")
    p_prep.add_argument("--run-id", default=None)
    p_prep.add_argument("--all-survivors", action="store_true")

    p_ing = sub.add_parser("ingest", help="Validate and ingest agent JSON verdict files.")
    p_ing.add_argument("--input", required=True, help="Path to JSON verdict file or directory.")
    p_ing.add_argument("--role", default="skeptic_subagent", choices=["skeptic_subagent", "orchestrator"])
    p_ing.add_argument("--model", default="Hydrogen High")
    p_ing.add_argument("--run-id", default=None)

    p_orch = sub.add_parser("orchestrator-packet", help="Generate orchestrator brief JSON from DB.")
    p_orch.add_argument("--run-id", default=None)

    args = parser.parse_args()
    cfg = load_config()
    conn = init_db(DEFAULT_DB_PATH)
    try:
        if args.cmd == "prepare":
            manifest = prepare_agent_bundles(conn, cfg=cfg, run_id=args.run_id, all_survivors=args.all_survivors)
            print(json.dumps(manifest, indent=2))
        elif args.cmd == "ingest":
            res = ingest_verdict_files(
                conn, input_path=args.input, reviewer_role=args.role, model_name=args.model, run_id=args.run_id
            )
            print(json.dumps(res, indent=2))
        elif args.cmd == "orchestrator-packet":
            out = build_orchestrator_packet(conn, run_id=args.run_id)
            print(str(out))
    finally:
        conn.close()


if __name__ == "__main__":
    main()
