"""Fink LSST Track A & Track B batched ingestion, forced photometry, cutouts, and WCS orientation."""

from __future__ import annotations

import csv
import io
import logging
import math
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
import requests
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from PIL import Image

from src import PROJECT_ROOT, build_retry_session, load_config
from src.schema_sync import (
    discover_bad_pixel_flags,
    discover_track_a_tags,
    discover_track_b_tags,
    validate_columns,
)
from src.sync_tns import angular_separation_arcsec

logger = logging.getLogger(__name__)

AB_ZP_NJY = 31.4
MISSING_SENTINELS = {"", "nan", "none", "null", "fail", "unknown", "-"}


def clean_xm_value(val: Any) -> Any:
    """Normalize Fink crossmatch sentinel strings ('nan', 'Fail', etc.) and NaNs to None."""
    if val is None:
        return None
    if isinstance(val, float) and math.isnan(val):
        return None
    if isinstance(val, str):
        stripped = val.strip()
        if stripped.lower() in MISSING_SENTINELS:
            return None
        return stripped
    return val


def flux_to_ab_mag(flux_njy: float | None, flux_err_njy: float | None = None) -> tuple[float | None, float | None]:
    """Convert nanoJansky flux to AB magnitude ONLY when flux > 0."""
    if flux_njy is None or not math.isfinite(float(flux_njy)) or float(flux_njy) <= 0.0:
        return None, None
    f = float(flux_njy)
    mag = AB_ZP_NJY - 2.5 * math.log10(f)
    mag_err: float | None = None
    if flux_err_njy is not None and math.isfinite(float(flux_err_njy)) and float(flux_err_njy) > 0.0:
        mag_err = (2.5 / math.log(10.0)) * (float(flux_err_njy) / f)
    return round(mag, 4), round(mag_err, 4) if mag_err is not None else None


def flux_limits_ab(flux_err_njy: float | None) -> tuple[float | None, float | None]:
    """Return honest 3-sigma and 5-sigma AB magnitude limits from nanoJansky flux error."""
    if flux_err_njy is None or not math.isfinite(float(flux_err_njy)) or float(flux_err_njy) <= 0.0:
        return None, None
    ferr = float(flux_err_njy)
    lim3 = AB_ZP_NJY - 2.5 * math.log10(3.0 * ferr)
    lim5 = AB_ZP_NJY - 2.5 * math.log10(5.0 * ferr)
    return round(lim3, 3), round(lim5, 3)


def mjd_tai_to_utc_iso(mjd_tai: float | None) -> str:
    """Convert MJD (TAI) from Rubin alerts to an ISO-8601 UTC timestamp string."""
    if mjd_tai is None or not math.isfinite(float(mjd_tai)):
        return ""
    t = Time(float(mjd_tai), format="mjd", scale="tai")
    return t.utc.strftime("%Y-%m-%dT%H:%M:%SZ")


def mjd_tai_to_jd_utc(mjd_tai: float) -> float:
    """Convert MJD (TAI) to JD (UTC) for SkyBoT queries."""
    t = Time(float(mjd_tai), format="mjd", scale="tai")
    return float(t.utc.jd)


def chile_night_id(mjd_tai: float) -> int:
    """Map an alert MJD to a distinct Chilean observing night (12:00 UTC boundary)."""
    return int(math.floor(float(mjd_tai) - 0.5))


def _fink_post_json(
    sess: requests.Session,
    base_url: str,
    endpoint: str,
    payload: dict[str, Any],
    timeout: int,
    polite_sleep: float,
) -> Any:
    url = f"{base_url.rstrip('/')}{endpoint}"
    resp = sess.post(url, json=payload, timeout=timeout)
    time.sleep(polite_sleep)
    if resp.status_code != 200:
        raise RuntimeError(f"Fink POST {endpoint} failed ({resp.status_code}): {resp.text[:250]}")
    return resp.json()


def _query_tag_window(
    sess: requests.Session,
    base_url: str,
    tag: str,
    start_dt: datetime,
    stop_dt: datetime,
    columns: list[str],
    limit: int,
    timeout: int,
    polite_sleep: float,
    depth: int = 0,
    max_depth: int = 3,
) -> list[dict[str, Any]]:
    """Query /api/v1/tags over [start_dt, stop_dt], bisecting recursively if truncated at limit."""
    payload = {
        "tag": tag,
        "startdate": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "stopdate": stop_dt.strftime("%Y-%m-%d %H:%M:%S"),
        "n": limit,
        "columns": ",".join(columns),
    }
    rows = _fink_post_json(sess, base_url, "/api/v1/tags", payload, timeout, polite_sleep)
    if not isinstance(rows, list):
        return []
    if len(rows) >= limit and depth < max_depth and (stop_dt - start_dt).total_seconds() > 300:
        mid_dt = start_dt + (stop_dt - start_dt) / 2
        logger.info("Tag '%s' hit n=%d; bisecting [%s, %s] at depth %d.", tag, limit, start_dt, stop_dt, depth + 1)
        left = _query_tag_window(
            sess, base_url, tag, start_dt, mid_dt, columns, limit, timeout, polite_sleep, depth + 1, max_depth
        )
        right = _query_tag_window(
            sess, base_url, tag, mid_dt, stop_dt, columns, limit, timeout, polite_sleep, depth + 1, max_depth
        )
        seen: dict[str, dict[str, Any]] = {}
        for row in left + right:
            sid = str(row.get("r:diaSourceId") or f"{row.get('r:diaObjectId')}_{row.get('r:midpointMjdTai')}")
            seen[sid] = row
        return list(seen.values())
    return rows


def deduplicate_track_a_objects(
    alert_rows_by_tag: dict[str, list[dict[str, Any]]],
    radius_arcsec: float = 3.0,
) -> list[dict[str, Any]]:
    """Collapse per-alert rows into spatially deduplicated Track A objects (3 arcsec cluster)."""
    by_oid: dict[str, dict[str, Any]] = {}
    for tag, rows in alert_rows_by_tag.items():
        for row in rows:
            oid_raw = row.get("r:diaObjectId")
            if oid_raw in (None, 0, "0", ""):
                continue
            oid = str(oid_raw)
            mjd = float(row.get("r:midpointMjdTai") or 0.0)
            snr = float(row.get("r:snr") or 0.0)
            ra = float(row["r:ra"])
            dec = float(row["r:dec"])
            entry = by_oid.get(oid)
            if entry is None:
                by_oid[oid] = {
                    "primary_id": oid,
                    "ra": ra,
                    "dec": dec,
                    "latest_mjd": mjd,
                    "max_snr": snr,
                    "latest_dia_source_id": str(row.get("r:diaSourceId") or ""),
                    "tags": {tag},
                    "merged_ids": [oid],
                }
            else:
                entry["tags"].add(tag)
                if mjd >= entry["latest_mjd"]:
                    entry["latest_mjd"] = mjd
                    entry["ra"] = ra
                    entry["dec"] = dec
                    entry["latest_dia_source_id"] = str(row.get("r:diaSourceId") or entry["latest_dia_source_id"])
                if snr > entry["max_snr"]:
                    entry["max_snr"] = snr

    # Sort descending by max_snr and latest_mjd so the strongest/newest cluster anchor wins
    ordered = sorted(by_oid.values(), key=lambda x: (x["max_snr"], x["latest_mjd"]), reverse=True)
    clusters: list[dict[str, Any]] = []
    for item in ordered:
        matched_cluster: dict[str, Any] | None = None
        for cl in clusters:
            if abs(cl["dec"] - item["dec"]) * 3600.0 > radius_arcsec:
                continue
            if angular_separation_arcsec(cl["ra"], cl["dec"], item["ra"], item["dec"]) <= radius_arcsec:
                matched_cluster = cl
                break
        if matched_cluster is None:
            clusters.append(item)
        else:
            matched_cluster["tags"].update(item["tags"])
            matched_cluster["merged_ids"].extend(item["merged_ids"])
            if item["latest_mjd"] > matched_cluster["latest_mjd"]:
                matched_cluster["latest_mjd"] = item["latest_mjd"]
                matched_cluster["latest_dia_source_id"] = item["latest_dia_source_id"]
    for cl in clusters:
        cl["tags"] = sorted(cl["tags"])
        cl["merged_ids"] = sorted(set(cl["merged_ids"]))
    return clusters


def _batch_post_by_dia_object_id(
    sess: requests.Session,
    base_url: str,
    endpoint: str,
    dia_object_ids: list[str],
    columns: list[str],
    batch_size: int,
    timeout: int,
    polite_sleep: float,
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {oid: [] for oid in dia_object_ids}
    for i in range(0, len(dia_object_ids), batch_size):
        chunk = dia_object_ids[i : i + batch_size]
        payload = {"diaObjectId": ",".join(chunk), "columns": ",".join(columns)}
        rows = _fink_post_json(sess, base_url, endpoint, payload, timeout, polite_sleep)
        if not isinstance(rows, list):
            continue
        for row in rows:
            oid = str(row.get("r:diaObjectId") or "")
            if oid in grouped:
                grouped[oid].append(row)
    return grouped


def _flag_is_true(val: Any) -> bool:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        return val.strip().lower() in ("true", "1", "t", "yes")
    return False


def _summarize_track_a_photometry(
    sources_rows: list[dict[str, Any]],
    fp_rows: list[dict[str, Any]],
    flag_groups: dict[str, list[str]],
    hist_days_before: float = 30.0,
) -> dict[str, Any]:
    """Build full detection + forced-photometry summary, last non-detection, and baseline checks."""
    injected_cols = flag_groups["injected"]
    hard_cols = flag_groups["hard_pixel"]

    detections: list[dict[str, Any]] = []
    any_injected = False
    clean_detections: list[dict[str, Any]] = []

    for row in sorted(sources_rows, key=lambda r: float(r.get("r:midpointMjdTai") or 0.0)):
        mjd = float(row.get("r:midpointMjdTai") or 0.0)
        flux = row.get("r:psfFlux")
        ferr = row.get("r:psfFluxErr")
        snr = float(row.get("r:snr") or 0.0)
        mag, mag_err = flux_to_ab_mag(flux, ferr)
        lim3, lim5 = flux_limits_ab(ferr)

        inj_hits = [c.replace("r:", "") for c in injected_cols if _flag_is_true(row.get(c))]
        hard_hits = [c.replace("r:", "") for c in hard_cols if _flag_is_true(row.get(c))]
        if inj_hits:
            any_injected = True
        is_dipole = _flag_is_true(row.get("r:isDipole"))
        is_negative = _flag_is_true(row.get("r:isNegative"))
        is_clean = not inj_hits and not hard_hits and not is_dipole and not is_negative and (flux or 0.0) > 0

        det = {
            "diaSourceId": str(row.get("r:diaSourceId") or ""),
            "mjd_tai": mjd,
            "utc": mjd_tai_to_utc_iso(mjd),
            "night_id": chile_night_id(mjd),
            "band": str(row.get("r:band") or ""),
            "psfFlux": float(flux) if flux is not None else None,
            "psfFluxErr": float(ferr) if ferr is not None else None,
            "snr": snr,
            "mag_ab": mag,
            "mag_err": mag_err,
            "limit_3sig": lim3,
            "limit_5sig": lim5,
            "reliability": float(row["r:reliability"]) if row.get("r:reliability") is not None else None,
            "extendedness": float(row["r:extendedness"]) if row.get("r:extendedness") is not None else None,
            "is_dipole": is_dipole,
            "is_negative": is_negative,
            "injected_flags": inj_hits,
            "hard_pixel_flags": hard_hits,
            "is_clean": is_clean,
        }
        detections.append(det)
        if is_clean:
            clean_detections.append(det)

    first_mjd = clean_detections[0]["mjd_tai"] if clean_detections else (detections[0]["mjd_tai"] if detections else None)
    last_mjd = clean_detections[-1]["mjd_tai"] if clean_detections else (detections[-1]["mjd_tai"] if detections else None)
    last_det = clean_detections[-1] if clean_detections else (detections[-1] if detections else None)

    mags = [d["mag_ab"] for d in clean_detections if d["mag_ab"] is not None]
    peak_mag = min(mags) if mags else None
    max_snr = max((d["snr"] for d in clean_detections), default=(max((d["snr"] for d in detections), default=0.0)))
    distinct_nights = sorted(set(d["night_id"] for d in clean_detections))
    bands = sorted(set(d["band"] for d in clean_detections if d["band"]))

    # Rise/fade rate in latest band with >= 2 clean points separated by >= 0.15d
    mag_rate_per_day: float | None = None
    if last_det and last_det["band"]:
        same_band = [d for d in clean_detections if d["band"] == last_det["band"] and d["mag_ab"] is not None]
        if len(same_band) >= 2 and (same_band[-1]["mjd_tai"] - same_band[0]["mjd_tai"]) >= 0.15:
            dt = same_band[-1]["mjd_tai"] - same_band[0]["mjd_tai"]
            mag_rate_per_day = round((same_band[-1]["mag_ab"] - same_band[0]["mag_ab"]) / dt, 3)

    # Closest g - r color within 1.5 days
    g_dets = [d for d in clean_detections if d["band"] == "g" and d["mag_ab"] is not None]
    r_dets = [d for d in clean_detections if d["band"] == "r" and d["mag_ab"] is not None]
    g_minus_r: float | None = None
    best_dt = 1.5
    for gd in g_dets:
        for rd in r_dets:
            dt = abs(gd["mjd_tai"] - rd["mjd_tai"])
            if dt <= best_dt:
                best_dt = dt
                g_minus_r = round(gd["mag_ab"] - rd["mag_ab"], 3)

    # Forced photometry processing
    forced_phot: list[dict[str, Any]] = []
    for row in sorted(fp_rows, key=lambda r: float(r.get("r:midpointMjdTai") or 0.0)):
        mjd = float(row.get("r:midpointMjdTai") or 0.0)
        flux = row.get("r:psfFlux")
        ferr = row.get("r:psfFluxErr")
        snr = (float(flux) / float(ferr)) if (flux is not None and ferr not in (None, 0.0)) else None
        mag, mag_err = flux_to_ab_mag(flux, ferr)
        lim3, lim5 = flux_limits_ab(ferr)
        forced_phot.append(
            {
                "mjd_tai": mjd,
                "utc": mjd_tai_to_utc_iso(mjd),
                "band": str(row.get("r:band") or ""),
                "psfFlux": float(flux) if flux is not None else None,
                "psfFluxErr": float(ferr) if ferr is not None else None,
                "flux_snr": round(snr, 2) if snr is not None else None,
                "mag_ab": mag,
                "mag_err": mag_err,
                "limit_3sig": lim3,
                "limit_5sig": lim5,
            }
        )

    last_non_detection: dict[str, Any] | None = None
    hist_gt3sig = 0
    hist_gt5sig = 0
    hist_mags: list[float] = []
    if first_mjd is not None:
        pre_nondets = [
            fp
            for fp in forced_phot
            if fp["mjd_tai"] < (first_mjd - 0.1)
            and fp["flux_snr"] is not None
            and fp["flux_snr"] < 3.0
            and fp["limit_5sig"] is not None
        ]
        if pre_nondets:
            last_non_detection = pre_nondets[-1]

        hist_cutoff = first_mjd - hist_days_before
        for fp in forced_phot:
            if fp["mjd_tai"] <= hist_cutoff and fp["flux_snr"] is not None:
                if fp["flux_snr"] > 3.0:
                    hist_gt3sig += 1
                    if fp["mag_ab"] is not None:
                        hist_mags.append(fp["mag_ab"])
                if fp["flux_snr"] > 5.0:
                    hist_gt5sig += 1

    hist_median_mag = float(np.median(hist_mags)) if hist_mags else None
    rebrightening_delta = (
        round(hist_median_mag - peak_mag, 3) if (hist_median_mag is not None and peak_mag is not None) else None
    )

    return {
        "detections": detections,
        "forced_photometry": forced_phot,
        "any_injected": any_injected,
        "n_total_detections": len(detections),
        "n_clean_detections": len(clean_detections),
        "n_distinct_nights": len(distinct_nights),
        "first_mjd": first_mjd,
        "last_mjd": last_mjd,
        "last_mag_ab": last_det["mag_ab"] if last_det else None,
        "last_mag_err": last_det["mag_err"] if last_det else None,
        "last_flux_njy": last_det["psfFlux"] if last_det else None,
        "last_flux_err_njy": last_det["psfFluxErr"] if last_det else None,
        "last_band": last_det["band"] if last_det else None,
        "peak_mag_ab": peak_mag,
        "max_snr": round(max_snr, 2),
        "bands": bands,
        "mag_rate_per_day": mag_rate_per_day,
        "g_minus_r": g_minus_r,
        "last_non_detection": last_non_detection,
        "hist_gt3sig_count": hist_gt3sig,
        "hist_gt5sig_count": hist_gt5sig,
        "hist_median_mag": round(hist_median_mag, 3) if hist_median_mag is not None else None,
        "rebrightening_delta_mag": rebrightening_delta,
    }


def _extract_track_a_crossmatch(sources_rows: list[dict[str, Any]], obj_row: dict[str, Any] | None) -> dict[str, Any]:
    """Merge the latest Fink science module outputs and catalog cross-matches for a Track A object."""
    sorted_rows = sorted(sources_rows, key=lambda r: float(r.get("r:midpointMjdTai") or 0.0))
    xm: dict[str, Any] = {}
    f_keys = [
        "f:clf_cats_class",
        "f:clf_cats_score",
        "f:clf_earlySNIa_score",
        "f:clf_snnSnVsOthers_score",
        "f:clf_elephant_kstest_science",
        "f:clf_elephant_kstest_template",
        "f:xm_gaiadr3_DR3Name",
        "f:xm_gaiadr3_Plx",
        "f:xm_gaiadr3_e_Plx",
        "f:xm_gaiadr3_VarFlag",
        "f:xm_vsx_Type",
        "f:xm_gcvs_type",
        "f:xm_simbad_otype",
        "f:xm_milliquas_type",
        "f:xm_milliquas_redshift",
        "f:xm_spicy_class",
        "f:xm_x3hsp_type",
        "f:xm_x4lac_type",
        "f:xm_tns_fullname",
        "f:xm_tns_redshift",
        "f:xm_tns_type",
        "f:xm_mangrove_2MASS_name",
        "f:xm_mangrove_HyperLEDA_name",
        "f:xm_mangrove_ang_dist",
        "f:xm_mangrove_lum_dist",
        "f:xm_legacydr8_zphot",
        "f:xm_legacydr8_e_zphot",
        "f:xm_legacydr8_fqual",
        "f:xm_legacydr8_pstar",
    ]
    for k in f_keys:
        short = k.replace("f:", "")
        val = None
        for row in reversed(sorted_rows):
            v = clean_xm_value(row.get(k))
            if v is not None and v != -1:
                val = v
                break
        if val is None and sorted_rows:
            v0 = clean_xm_value(sorted_rows[-1].get(k))
            val = None if v0 == -1 else v0
        xm[short] = val

    if obj_row:
        xm["main_label_classifier"] = clean_xm_value(obj_row.get("f:main_label_classifier"))
        xm["main_label_crossmatch"] = clean_xm_value(obj_row.get("f:main_label_crossmatch"))
        xm["is_sso"] = obj_row.get("f:is_sso")
        xm["is_cataloged"] = obj_row.get("f:is_cataloged")
        xm["nDiaSources_obj"] = obj_row.get("r:nDiaSources")
    return xm


def ingest_track_a(
    cfg: dict[str, Any] | None = None,
    lookback_hours: float | None = None,
    schemas_dir: Path | None = None,
    session: requests.Session | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Ingest Track A extragalactic/anomaly candidates, full alert history, and forced photometry."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    disc_cfg = cfg["discovery"]
    veto_cfg = cfg["veto"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    timeout = int(api_cfg.get("timeout_seconds", 30))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.2))
    batch_size = int(api_cfg.get("batch_size", 40))
    limit = int(disc_cfg.get("tags_limit_per_query", 5000))
    max_depth = int(disc_cfg.get("max_tag_bisect_depth", 3))
    hours = float(lookback_hours if lookback_hours is not None else disc_cfg.get("default_lookback_hours", 24))
    sess = session or build_retry_session(max_retries=int(api_cfg.get("max_retries", 3)))

    stop_dt = now_utc or datetime.now(timezone.utc)
    start_dt = stop_dt - timedelta(hours=hours)

    track_a_tags = discover_track_a_tags(cfg, schemas_dir=schemas_dir)
    tag_cols = validate_columns(
        "tags_schema",
        [
            "r:diaObjectId",
            "r:diaSourceId",
            "r:ra",
            "r:dec",
            "r:midpointMjdTai",
            "r:psfFlux",
            "r:psfFluxErr",
            "r:band",
            "r:snr",
            "r:ssObjectId",
            "r:isDipole",
            "r:isNegative",
            "r:reliability",
        ],
        schemas_dir=schemas_dir,
    )

    alert_rows_by_tag: dict[str, list[dict[str, Any]]] = {}
    total_raw = 0
    for tag in track_a_tags:
        rows = _query_tag_window(
            sess, base_url, tag, start_dt, stop_dt, tag_cols, limit, timeout, polite_sleep, 0, max_depth
        )
        alert_rows_by_tag[tag] = rows
        total_raw += len(rows)
        logger.info("Track A tag '%s': %d alerts in last %.1fh.", tag, len(rows), hours)

    clusters = deduplicate_track_a_objects(
        alert_rows_by_tag, radius_arcsec=float(disc_cfg.get("dedup_radius_arcsec", 3.0))
    )
    logger.info("Track A deduplicated %d alerts into %d unique sky objects.", total_raw, len(clusters))
    if not clusters:
        return {"candidates": [], "total_raw": total_raw, "total_dedup": 0, "tags_queried": track_a_tags}

    flag_groups = discover_bad_pixel_flags(schemas_dir=schemas_dir)
    base_source_cols = [
        "r:diaObjectId",
        "r:diaSourceId",
        "r:ra",
        "r:dec",
        "r:midpointMjdTai",
        "r:psfFlux",
        "r:psfFluxErr",
        "r:band",
        "r:snr",
        "r:ssObjectId",
        "r:isDipole",
        "r:isNegative",
        "r:reliability",
        "r:extendedness",
        "r:psfChi2",
        "f:clf_cats_class",
        "f:clf_cats_score",
        "f:clf_earlySNIa_score",
        "f:clf_snnSnVsOthers_score",
        "f:clf_elephant_kstest_science",
        "f:clf_elephant_kstest_template",
        "f:xm_gaiadr3_DR3Name",
        "f:xm_gaiadr3_Plx",
        "f:xm_gaiadr3_e_Plx",
        "f:xm_gaiadr3_VarFlag",
        "f:xm_vsx_Type",
        "f:xm_gcvs_type",
        "f:xm_simbad_otype",
        "f:xm_milliquas_type",
        "f:xm_milliquas_redshift",
        "f:xm_spicy_class",
        "f:xm_x3hsp_type",
        "f:xm_x4lac_type",
        "f:xm_tns_fullname",
        "f:xm_tns_redshift",
        "f:xm_tns_type",
        "f:xm_mangrove_2MASS_name",
        "f:xm_mangrove_HyperLEDA_name",
        "f:xm_mangrove_ang_dist",
        "f:xm_mangrove_lum_dist",
        "f:xm_legacydr8_zphot",
        "f:xm_legacydr8_e_zphot",
        "f:xm_legacydr8_fqual",
        "f:xm_legacydr8_pstar",
    ]
    source_cols = validate_columns(
        "sources",
        sorted(set(base_source_cols + flag_groups["injected"] + flag_groups["hard_pixel"])),
        schemas_dir=schemas_dir,
    )
    object_cols = validate_columns(
        "objects",
        [
            "r:diaObjectId",
            "r:nDiaSources",
            "r:firstDiaSourceMjdTai",
            "r:lastDiaSourceMjdTai",
            "f:main_label_classifier",
            "f:main_label_crossmatch",
            "f:is_sso",
            "f:is_cataloged",
        ],
        schemas_dir=schemas_dir,
    )
    fp_cols = validate_columns(
        "fp",
        ["r:diaObjectId", "r:midpointMjdTai", "r:psfFlux", "r:psfFluxErr", "r:band"],
        schemas_dir=schemas_dir,
    )

    oids = [cl["primary_id"] for cl in clusters]
    sources_map = _batch_post_by_dia_object_id(
        sess, base_url, "/api/v1/sources", oids, source_cols, batch_size, timeout, polite_sleep
    )
    objects_map = _batch_post_by_dia_object_id(
        sess, base_url, "/api/v1/objects", oids, object_cols, batch_size, timeout, polite_sleep
    )
    fp_map = _batch_post_by_dia_object_id(
        sess, base_url, "/api/v1/fp", oids, fp_cols, batch_size, timeout, polite_sleep
    )

    hist_days = float(veto_cfg.get("fp_historical_days_before", 30.0))
    candidates: list[dict[str, Any]] = []
    for cl in clusters:
        oid = cl["primary_id"]
        s_rows = sources_map.get(oid, [])
        obj_row = (objects_map.get(oid) or [None])[0]
        fp_rows = fp_map.get(oid, [])
        phot = _summarize_track_a_photometry(s_rows, fp_rows, flag_groups, hist_days_before=hist_days)
        xm = _extract_track_a_crossmatch(s_rows, obj_row)
        xm["merged_dia_object_ids"] = cl["merged_ids"]

        latest_sid = phot["detections"][-1]["diaSourceId"] if phot["detections"] else cl["latest_dia_source_id"]
        candidates.append(
            {
                "candidate_id": f"A:{oid}",
                "track": "A",
                "primary_id": oid,
                "latest_dia_source_id": latest_sid,
                "ss_designation": None,
                "ra": cl["ra"],
                "dec": cl["dec"],
                "first_mjd": phot["first_mjd"],
                "last_mjd": phot["last_mjd"],
                "last_mag_ab": phot["last_mag_ab"],
                "last_band": phot["last_band"],
                "peak_mag_ab": phot["peak_mag_ab"],
                "max_snr": phot["max_snr"],
                "n_clean_detections": phot["n_clean_detections"],
                "n_distinct_nights": phot["n_distinct_nights"],
                "tags": cl["tags"],
                "bands": phot["bands"],
                "photometry": phot,
                "crossmatch": xm,
                "cutout_metrics": {},
            }
        )

    return {
        "candidates": candidates,
        "total_raw": total_raw,
        "total_dedup": len(candidates),
        "tags_queried": track_a_tags,
    }


def _sync_ssoft_csv(
    sess: requests.Session,
    base_url: str,
    cache_path: Path,
    timeout: int,
    polite_sleep: float,
) -> list[dict[str, str]]:
    """Fetch and cache Fink's SSoFT phase-curve summary CSV."""
    refresh = not cache_path.exists()
    if not refresh:
        age_hours = (time.time() - cache_path.stat().st_mtime) / 3600.0
        refresh = age_hours >= 12.0
    if refresh:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        resp = sess.post(
            f"{base_url}/api/v1/ssoft",
            json={
                "columns": "sso_name,sso_number,designation,last_jd,n_obs,rms,chi2red,median_error_phot,fit",
                "output-format": "csv",
            },
            timeout=max(timeout, 60),
        )
        time.sleep(polite_sleep)
        if resp.status_code == 200 and resp.content:
            cache_path.write_bytes(resp.content)
        else:
            logger.warning("SSoFT CSV refresh returned HTTP %s", resp.status_code)

    if not cache_path.exists():
        return []
    with cache_path.open("r", encoding="utf-8", errors="replace", newline="") as fh:
        return list(csv.DictReader(fh))


def _resolve_ssodnet_designation(
    sess: requests.Session,
    base_url: str,
    ss_object_id: str,
    timeout: int,
    polite_sleep: float,
) -> tuple[str | None, str | None]:
    """Resolve an LSST ssObjectId to (packed_designation, unpacked_designation)."""
    try:
        rows = _fink_post_json(
            sess,
            base_url,
            "/api/v1/resolver",
            {"resolver": "ssodnet", "name_or_id": str(ss_object_id), "reverse": True},
            timeout,
            polite_sleep,
        )
    except Exception as exc:
        logger.debug("ssodnet reverse resolver error for %s: %s", ss_object_id, exc)
        return None, None
    if isinstance(rows, list) and rows:
        packed = rows[0].get("r:packed_primary_provisional_designation")
        unpacked = rows[0].get("r:unpacked_primary_provisional_designation")
        return (str(packed) if packed else None), (str(unpacked) if unpacked else None)
    return None, None


def _summarize_track_b_sso(
    sso_rows: list[dict[str, Any]],
    flag_groups: dict[str, list[str]],
    ssoft_info: dict[str, Any] | None,
    assumed_psf_fwhm_arcsec: float = 0.9,
) -> dict[str, Any]:
    """Summarize Solar System lightcurve, outburst jumps, phase residuals, and extendedness."""
    injected_cols = flag_groups["injected"]
    hard_cols = flag_groups["hard_pixel"]

    detections: list[dict[str, Any]] = []
    clean_detections: list[dict[str, Any]] = []
    any_injected = False

    for row in sorted(sso_rows, key=lambda r: float(r.get("r:midpointMjdTai") or 0.0)):
        mjd = float(row.get("r:midpointMjdTai") or 0.0)
        flux = row.get("r:psfFlux")
        ferr = row.get("r:psfFluxErr")
        snr = float(row.get("r:snr") or 0.0)
        mag, mag_err = flux_to_ab_mag(flux, ferr)
        eph_vmag = float(row["r:ephVmag"]) if row.get("r:ephVmag") is not None else None
        resid = round(mag - eph_vmag, 3) if (mag is not None and eph_vmag is not None) else None

        inj_hits = [c.replace("r:", "") for c in injected_cols if _flag_is_true(row.get(c))]
        hard_hits = [c.replace("r:", "") for c in hard_cols if _flag_is_true(row.get(c))]
        if inj_hits:
            any_injected = True
        is_dipole = _flag_is_true(row.get("r:isDipole"))
        is_negative = _flag_is_true(row.get("r:isNegative"))
        is_clean = not inj_hits and not hard_hits and not is_dipole and not is_negative and (flux or 0.0) > 0

        eph_rate = float(row["r:ephRate"]) if row.get("r:ephRate") is not None else None
        exp_time = float(row["r:exposureTime"]) if row.get("r:exposureTime") is not None else 30.0
        # ephRate is deg/day -> deg/day * 3600 / 86400 = ephRate / 24.0 arcsec/s
        expected_trail = round((abs(eph_rate) / 24.0) * exp_time, 3) if eph_rate else None
        ext_val = float(row["r:extendedness"]) if row.get("r:extendedness") is not None else None

        det = {
            "diaSourceId": str(row.get("r:diaSourceId") or ""),
            "mjd_tai": mjd,
            "utc": mjd_tai_to_utc_iso(mjd),
            "night_id": chile_night_id(mjd),
            "band": str(row.get("r:band") or ""),
            "ra": float(row["r:ra"]) if row.get("r:ra") is not None else None,
            "dec": float(row["r:dec"]) if row.get("r:dec") is not None else None,
            "psfFlux": float(flux) if flux is not None else None,
            "psfFluxErr": float(ferr) if ferr is not None else None,
            "snr": snr,
            "mag_ab": mag,
            "mag_err": mag_err,
            "ephVmag": eph_vmag,
            "residual_mag": resid,
            "phaseAngle": float(row["r:phaseAngle"]) if row.get("r:phaseAngle") is not None else None,
            "extendedness": ext_val,
            "ephRate": eph_rate,
            "expected_trail_arcsec": expected_trail,
            "trailLength": float(row["r:trailLength"]) if row.get("r:trailLength") is not None else None,
            "is_dipole": is_dipole,
            "is_negative": is_negative,
            "injected_flags": inj_hits,
            "hard_pixel_flags": hard_hits,
            "is_clean": is_clean,
        }
        detections.append(det)
        if is_clean:
            clean_detections.append(det)

    # Estimate empirical sky motion if ephRate was 0/missing
    empirical_trail_arcsec: float | None = None
    if len(clean_detections) >= 2:
        rates_arcsec_s: list[float] = []
        for a, b in zip(clean_detections[:-1], clean_detections[1:]):
            dt_sec = (b["mjd_tai"] - a["mjd_tai"]) * 86400.0
            if 10.0 <= dt_sec <= 7200.0 and a["ra"] is not None and b["ra"] is not None:
                sep = angular_separation_arcsec(a["ra"], a["dec"], b["ra"], b["dec"])
                rates_arcsec_s.append(sep / dt_sec)
        if rates_arcsec_s:
            empirical_trail_arcsec = round(float(np.median(rates_arcsec_s)) * 30.0, 3)

    resids = [d["residual_mag"] for d in clean_detections if d["residual_mag"] is not None]
    outburst_jump_mag: float | None = None
    phase_residual_rms: float | None = None
    if len(resids) >= 2:
        med_res = float(np.median(resids))
        # Negative residual = brighter than predicted
        outburst_jump_mag = round(min(r - med_res for r in resids), 3)
        phase_residual_rms = round(float(np.sqrt(np.mean(np.square([r - med_res for r in resids])))), 3)
    elif len(clean_detections) >= 2:
        # When ephVmag is missing, measure brightening jumps strictly within the same filter band
        by_band: dict[str, list[float]] = {}
        for d in clean_detections:
            if d["mag_ab"] is not None and d["band"]:
                by_band.setdefault(d["band"], []).append(float(d["mag_ab"]))
        band_jumps = []
        for bmags in by_band.values():
            if len(bmags) >= 2:
                med_m = float(np.median(bmags))
                band_jumps.append(min(m - med_m for m in bmags))
        if band_jumps:
            outburst_jump_mag = round(min(band_jumps), 3)

    if phase_residual_rms is None and ssoft_info and ssoft_info.get("rms") is not None:
        phase_residual_rms = round(float(ssoft_info["rms"]), 3)

    clean_exts = [d["extendedness"] for d in clean_detections if d["extendedness"] is not None]
    max_ext = round(max(clean_exts), 3) if clean_exts else None

    # Expected trail on the detection showing highest extendedness
    best_trail_est = empirical_trail_arcsec or 0.0
    if clean_detections:
        ext_det = max(clean_detections, key=lambda d: d["extendedness"] if d["extendedness"] is not None else -1.0)
        if ext_det["expected_trail_arcsec"] and ext_det["expected_trail_arcsec"] > 0:
            best_trail_est = ext_det["expected_trail_arcsec"]

    last_det = clean_detections[-1] if clean_detections else (detections[-1] if detections else None)
    mags = [d["mag_ab"] for d in clean_detections if d["mag_ab"] is not None]
    max_snr = max((d["snr"] for d in clean_detections), default=(max((d["snr"] for d in detections), default=0.0)))
    distinct_nights = sorted(set(d["night_id"] for d in clean_detections))

    return {
        "detections": detections,
        "forced_photometry": [],
        "any_injected": any_injected,
        "n_total_detections": len(detections),
        "n_clean_detections": len(clean_detections),
        "n_distinct_nights": len(distinct_nights),
        "first_mjd": clean_detections[0]["mjd_tai"] if clean_detections else (detections[0]["mjd_tai"] if detections else None),
        "last_mjd": last_det["mjd_tai"] if last_det else None,
        "last_mag_ab": last_det["mag_ab"] if last_det else None,
        "last_mag_err": last_det["mag_err"] if last_det else None,
        "last_band": last_det["band"] if last_det else None,
        "peak_mag_ab": min(mags) if mags else None,
        "max_snr": round(max_snr, 2),
        "bands": sorted(set(d["band"] for d in clean_detections if d["band"])),
        "outburst_jump_mag": outburst_jump_mag,
        "phase_residual_rms": phase_residual_rms,
        "max_clean_extendedness": max_ext,
        "expected_trail_arcsec": round(best_trail_est, 3),
        "assumed_psf_fwhm_arcsec": assumed_psf_fwhm_arcsec,
        "ssoft": ssoft_info or {},
    }


def ingest_track_b(
    cfg: dict[str, Any] | None = None,
    lookback_hours: float | None = None,
    schemas_dir: Path | None = None,
    session: requests.Session | None = None,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    """Ingest Track B Solar System anomaly candidates via /api/v1/explore, /api/v1/ssoft, and /api/v1/sso."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    disc_cfg = cfg["discovery"]
    tb_cfg = cfg["track_b"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    timeout = int(api_cfg.get("timeout_seconds", 30))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.2))
    max_detail = int(disc_cfg.get("max_track_b_sso_detail", 30))
    hours = float(lookback_hours if lookback_hours is not None else disc_cfg.get("default_lookback_hours", 24))
    sess = session or build_retry_session(max_retries=int(api_cfg.get("max_retries", 3)))

    stop_dt = now_utc or datetime.now(timezone.utc)
    # Keep at least 72h window for SSO context if Rubin had an observing gap
    sso_window_hours = max(hours, 72.0)
    min_mjd_window = Time(stop_dt - timedelta(hours=sso_window_hours)).tai.mjd

    flag_groups = discover_bad_pixel_flags(schemas_dir=schemas_dir)
    explore_cols = validate_columns(
        "sources",
        sorted(
            set(
                [
                    "r:diaSourceId",
                    "r:ssObjectId",
                    "r:diaObjectId",
                    "r:ra",
                    "r:dec",
                    "r:midpointMjdTai",
                    "r:psfFlux",
                    "r:psfFluxErr",
                    "r:band",
                    "r:extendedness",
                    "r:snr",
                    "r:isDipole",
                    "r:isNegative",
                ]
                + flag_groups["injected"]
                + flag_groups["hard_pixel"]
            )
        ),
        schemas_dir=schemas_dir,
    )

    explore_rows = _fink_post_json(
        sess,
        base_url,
        "/api/v1/explore",
        {"class": "SSO/MPC", "columns": ",".join(explore_cols)},
        timeout,
        polite_sleep,
    )
    if not isinstance(explore_rows, list):
        explore_rows = []

    # Also query any API-supported SSO tags if Fink adds them in the future
    for sso_tag in discover_track_b_tags(cfg, schemas_dir=schemas_dir):
        extra = _query_tag_window(
            sess,
            base_url,
            sso_tag,
            stop_dt - timedelta(hours=hours),
            stop_dt,
            explore_cols,
            500,
            timeout,
            polite_sleep,
        )
        explore_rows.extend(extra)

    # SSoFT phase-curve outlier scan
    ssoft_rows = _sync_ssoft_csv(sess, base_url, PROJECT_ROOT / "data" / "ssoft_cache.csv", timeout, polite_sleep)
    ssoft_by_desig: dict[str, dict[str, Any]] = {}
    ssoft_outliers: list[dict[str, Any]] = []
    min_ssoft_jd = Time(stop_dt - timedelta(days=float(disc_cfg.get("ssoft_recent_days", 30)))).utc.jd

    for row in ssoft_rows:
        try:
            fit_code = int(float(row.get("fit") or -1))
            n_obs = int(float(row.get("n_obs") or 0))
            last_jd = float(row.get("last_jd") or 0.0)
            rms = float(row["rms"]) if row.get("rms") not in (None, "") else None
            chi2red = float(row["chi2red"]) if row.get("chi2red") not in (None, "") else None
        except ValueError:
            continue
        desig = (row.get("designation") or "").strip()
        sso_name = (row.get("sso_name") or "").strip()
        info = {
            "sso_name": sso_name,
            "sso_number": row.get("sso_number") or "",
            "designation": desig,
            "last_jd": last_jd,
            "n_obs": n_obs,
            "rms": rms,
            "chi2red": chi2red,
            "fit": fit_code,
        }
        if desig:
            ssoft_by_desig[desig] = info
        if sso_name:
            ssoft_by_desig[sso_name] = info

        if fit_code == 0 and n_obs >= int(disc_cfg.get("ssoft_min_obs", 5)) and last_jd >= min_ssoft_jd and rms is not None:
            is_outlier = rms >= float(disc_cfg.get("ssoft_min_rms_mag", 0.45)) or (
                chi2red is not None
                and chi2red >= float(disc_cfg.get("ssoft_min_chi2red", 50.0))
                and rms >= float(disc_cfg.get("ssoft_min_rms_with_chi2red", 0.30))
            )
            if is_outlier:
                ssoft_outliers.append(info)

    ssoft_outliers.sort(key=lambda x: ((x.get("rms") or 0.0), (x.get("chi2red") or 0.0)), reverse=True)

    # Deduplicate recent SSO/MPC rows by ssObjectId
    recent_by_sso: dict[str, dict[str, Any]] = {}
    for row in explore_rows:
        sso_id = str(row.get("r:ssObjectId") or "")
        if not sso_id or sso_id == "0":
            continue
        mjd = float(row.get("r:midpointMjdTai") or 0.0)
        if mjd < min_mjd_window:
            continue
        ext = float(row.get("r:extendedness") or 0.0)
        snr = float(row.get("r:snr") or 0.0)
        cur = recent_by_sso.get(sso_id)
        if cur is None or mjd > cur["latest_mjd"]:
            recent_by_sso[sso_id] = {
                "ssObjectId": sso_id,
                "latest_row": row,
                "latest_mjd": mjd,
                "max_ext": max(ext, cur["max_ext"] if cur else 0.0),
                "max_snr": max(snr, cur["max_snr"] if cur else 0.0),
            }

    # Prioritize extended/high-SNR recent SSOs up to max_detail
    prioritized_recent = sorted(
        recent_by_sso.values(),
        key=lambda x: (1 if x["max_ext"] > float(tb_cfg.get("extendedness_coma_threshold", 0.5)) else 0, x["max_ext"], x["max_snr"]),
        reverse=True,
    )
    selected_recent = prioritized_recent[:max_detail]
    remaining_budget = max(0, max_detail - len(selected_recent))
    selected_ssoft = ssoft_outliers[: max(remaining_budget, 5)]

    candidates: list[dict[str, Any]] = []
    seen_designations: set[str] = set()

    for item in selected_recent:
        sso_id = item["ssObjectId"]
        packed, unpacked = _resolve_ssodnet_designation(sess, base_url, sso_id, timeout, polite_sleep)
        query_name = packed or unpacked
        sso_rows: list[dict[str, Any]] = []
        if query_name:
            seen_designations.add(query_name)
            if unpacked:
                seen_designations.add(unpacked)
            try:
                # Deliberately omit `columns` on /api/v1/sso (passing f:sso_name causes Fink HTTP 500)
                resp_rows = _fink_post_json(sess, base_url, "/api/v1/sso", {"n_or_d": query_name}, timeout, polite_sleep)
                if isinstance(resp_rows, list):
                    sso_rows = resp_rows
            except Exception as exc:
                logger.warning("Track B /api/v1/sso failed for %s (%s): %s", sso_id, query_name, exc)

        if not sso_rows:
            sso_rows = [item["latest_row"]]

        desig = unpacked or str(sso_rows[-1].get("f:sso_name") or sso_rows[-1].get("r:designation") or packed or sso_id)
        ssoft_info = ssoft_by_desig.get(desig) or (ssoft_by_desig.get(unpacked) if unpacked else None)
        phot = _summarize_track_b_sso(
            sso_rows,
            flag_groups,
            ssoft_info,
            assumed_psf_fwhm_arcsec=float(tb_cfg.get("assumed_psf_fwhm_arcsec", 0.9)),
        )
        latest_row = sso_rows[-1]
        candidates.append(
            {
                "candidate_id": f"B:{sso_id}",
                "track": "B",
                "primary_id": sso_id,
                "latest_dia_source_id": str(latest_row.get("r:diaSourceId") or item["latest_row"].get("r:diaSourceId") or ""),
                "ss_designation": desig,
                "ra": float(latest_row.get("r:ra") or item["latest_row"].get("r:ra")),
                "dec": float(latest_row.get("r:dec") or item["latest_row"].get("r:dec")),
                "first_mjd": phot["first_mjd"],
                "last_mjd": phot["last_mjd"],
                "last_mag_ab": phot["last_mag_ab"],
                "last_band": phot["last_band"],
                "peak_mag_ab": phot["peak_mag_ab"],
                "max_snr": phot["max_snr"],
                "n_clean_detections": phot["n_clean_detections"],
                "n_distinct_nights": phot["n_distinct_nights"],
                "tags": ["SSO/MPC"],
                "bands": phot["bands"],
                "photometry": phot,
                "crossmatch": {"packed_designation": packed, "unpacked_designation": unpacked, "ssoft": ssoft_info or {}},
                "cutout_metrics": {},
            }
        )

    for outlier in selected_ssoft:
        desig = outlier["designation"] or outlier["sso_name"]
        if not desig or desig in seen_designations:
            continue
        seen_designations.add(desig)
        try:
            sso_rows = _fink_post_json(sess, base_url, "/api/v1/sso", {"n_or_d": desig}, timeout, polite_sleep)
        except Exception as exc:
            logger.debug("SSoFT outlier /api/v1/sso failed for %s: %s", desig, exc)
            continue
        if not isinstance(sso_rows, list) or not sso_rows:
            continue
        sso_id = str(sso_rows[-1].get("r:ssObjectId") or desig)
        if f"B:{sso_id}" in {c["candidate_id"] for c in candidates}:
            continue
        phot = _summarize_track_b_sso(
            sso_rows,
            flag_groups,
            outlier,
            assumed_psf_fwhm_arcsec=float(tb_cfg.get("assumed_psf_fwhm_arcsec", 0.9)),
        )
        latest_row = sso_rows[-1]
        candidates.append(
            {
                "candidate_id": f"B:{sso_id}",
                "track": "B",
                "primary_id": sso_id,
                "latest_dia_source_id": str(latest_row.get("r:diaSourceId") or ""),
                "ss_designation": desig,
                "ra": float(latest_row["r:ra"]),
                "dec": float(latest_row["r:dec"]),
                "first_mjd": phot["first_mjd"],
                "last_mjd": phot["last_mjd"],
                "last_mag_ab": phot["last_mag_ab"],
                "last_band": phot["last_band"],
                "peak_mag_ab": phot["peak_mag_ab"],
                "max_snr": phot["max_snr"],
                "n_clean_detections": phot["n_clean_detections"],
                "n_distinct_nights": phot["n_distinct_nights"],
                "tags": ["SSoFT_OUTLIER"],
                "bands": phot["bands"],
                "photometry": phot,
                "crossmatch": {"packed_designation": desig, "unpacked_designation": outlier["sso_name"], "ssoft": outlier},
                "cutout_metrics": {},
            }
        )

    logger.info(
        "Track B ingested %d SSO candidates (%d recent SSO/MPC, %d SSoFT outliers evaluated).",
        len(candidates),
        len(recent_by_sso),
        len(selected_ssoft),
    )
    return {"candidates": candidates, "total_raw": len(explore_rows)}


def _wcs_orientation_from_fits(fits_bytes: bytes) -> dict[str, Any]:
    """Extract WCS North/East orientation and parity from FITS Science cutout header."""
    try:
        with fits.open(io.BytesIO(fits_bytes)) as hdul:
            header = None
            for hdu in hdul:
                if hdu.data is not None and hdu.header.get("NAXIS", 0) >= 2:
                    header = hdu.header
                    break
            if header is None:
                return {"wcs_ok": False}

            cd: np.ndarray | None = None
            try:
                wcs = WCS(header).celestial
                if wcs.has_celestial:
                    cd = np.asarray(wcs.pixel_scale_matrix, dtype=float)
            except Exception:
                cd = None

            # Fallback when Fink Science cutout omits CTYPE1/CTYPE2 but provides PC/CD keywords
            if cd is None:
                if all(k in header for k in ("PC1_1", "PC1_2", "PC2_1", "PC2_2")):
                    cdelt1 = float(header.get("CDELT1", 1.0))
                    cdelt2 = float(header.get("CDELT2", 1.0))
                    cd = np.array(
                        [
                            [float(header["PC1_1"]) * cdelt1, float(header["PC1_2"]) * cdelt1],
                            [float(header["PC2_1"]) * cdelt2, float(header["PC2_2"]) * cdelt2],
                        ],
                        dtype=float,
                    )
                elif all(k in header for k in ("CD1_1", "CD1_2", "CD2_1", "CD2_2")):
                    cd = np.array(
                        [
                            [float(header["CD1_1"]), float(header["CD1_2"])],
                            [float(header["CD2_1"]), float(header["CD2_2"])],
                        ],
                        dtype=float,
                    )

            if cd is None:
                return {"wcs_ok": False}

            dx_ra, dx_dec = float(cd[0, 0]), float(cd[1, 0])
            dy_ra, dy_dec = float(cd[0, 1]), float(cd[1, 1])
            pix_scale = float(np.hypot(dx_ra, dx_dec)) * 3600.0
            det = dx_ra * dy_dec - dx_dec * dy_ra
            north_pa_deg = math.degrees(math.atan2(dy_ra, dy_dec))
            return {
                "wcs_ok": True,
                "pixel_scale_arcsec": round(pix_scale, 4),
                "north_pa_deg": round(north_pa_deg, 2),
                "det_sign": 1 if det > 0 else -1,
                "cd": [[dx_ra, dy_ra], [dx_dec, dy_dec]],
            }
    except Exception as exc:
        logger.debug("FITS WCS parse failed: %s", exc)
        return {"wcs_ok": False}


def orient_cutout_north_up_east_left(arr: np.ndarray, wcs_info: dict[str, Any]) -> np.ndarray:
    """Orient a 2D cutout array for origin='lower' plotting so North is up and East is left."""
    if not wcs_info.get("wcs_ok") or "cd" not in wcs_info:
        return arr
    cd = np.array(wcs_info["cd"], dtype=float)
    out = np.array(arr, dtype=float)
    # In astronomical sky display with origin='lower', +x (right) should be West (-RA), +y (up) should be North (+Dec),
    # meaning det(CD) = dRA/dx * dDec/dy - dDec/dx * dRA/dy < 0.
    det = cd[0, 0] * cd[1, 1] - cd[1, 0] * cd[0, 1]
    if det > 0:
        out = np.fliplr(out)
        cd[:, 0] = -cd[:, 0]
    # Pick best 90-deg rotation so +y aligns closest to North (+Dec) and +x closest to West (-RA)
    best_k = 0
    best_score = -1e9
    for k in range(4):
        rot_cd = cd.copy()
        for _ in range(k):
            # np.rot90(m, 1) turns old +y into -x and old +x into +y
            rot_cd = np.column_stack((-rot_cd[:, 1], rot_cd[:, 0]))
        score = rot_cd[1, 1] - rot_cd[0, 0]
        if score > best_score:
            best_score = score
            best_k = k
    if best_k:
        out = np.rot90(out, k=best_k)
    return out


def fetch_cutout_arrays(
    candidate: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    session: requests.Session | None = None,
) -> dict[str, np.ndarray]:
    """Fetch 32x32 Science, Template, and Difference arrays from Fink cutouts endpoint."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    timeout = int(api_cfg.get("cutout_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.1))
    sess = session or build_retry_session(max_retries=int(api_cfg.get("cutout_max_retries", 1)))

    sid = str(candidate.get("latest_dia_source_id") or "")
    cutout_arrays: dict[str, np.ndarray] = {}
    if not sid:
        return cutout_arrays
    try:
        arr_data = _fink_post_json(
            sess,
            base_url,
            "/api/v1/cutouts",
            {"diaSourceId": sid, "kind": "All", "output-format": "array"},
            timeout,
            polite_sleep,
        )
        if isinstance(arr_data, dict):
            for key, label in [
                ("b:cutoutScience", "science"),
                ("b:cutoutTemplate", "template"),
                ("b:cutoutDifference", "difference"),
            ]:
                raw = arr_data.get(key)
                if isinstance(raw, list) and raw:
                    cutout_arrays[label] = np.array(raw, dtype=float)
    except Exception as exc:
        logger.warning("Cutout array fetch failed for diaSourceId %s: %s", sid, exc)
    return cutout_arrays


def enrich_visuals_with_wcs_and_desi(
    candidate: dict[str, Any],
    cutout_arrays: dict[str, np.ndarray],
    cfg: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    fetch_desi: bool = True,
) -> dict[str, Any]:
    """Fetch FITS WCS orientation + optional DESI Legacy DR10 host cutout for surviving finalists."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    rep_cfg = cfg["reporting"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    cutout_timeout = int(api_cfg.get("cutout_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    ext_timeout = int(api_cfg.get("external_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.1))
    sess = session or build_retry_session(max_retries=int(api_cfg.get("cutout_max_retries", 1)))

    sid = str(candidate.get("latest_dia_source_id") or "")
    wcs_info: dict[str, Any] = {"wcs_ok": False, "pixel_scale_arcsec": 0.2}
    if sid:
        try:
            fits_resp = sess.post(
                f"{base_url}/api/v1/cutouts",
                json={"diaSourceId": sid, "kind": "Science", "output-format": "FITS"},
                timeout=cutout_timeout,
            )
            time.sleep(polite_sleep)
            if fits_resp.status_code == 200 and fits_resp.content.startswith(b"SIMPLE"):
                parsed_wcs = _wcs_orientation_from_fits(fits_resp.content)
                if parsed_wcs.get("wcs_ok"):
                    wcs_info = parsed_wcs
        except Exception as exc:
            logger.debug("FITS cutout orientation fetch failed for %s: %s", sid, exc)

    oriented_arrays = {
        k: orient_cutout_north_up_east_left(v, wcs_info) for k, v in cutout_arrays.items()
    }

    ra = candidate.get("ra")
    dec = candidate.get("dec")
    desi_img: np.ndarray | None = None
    dr10_available = False
    if fetch_desi and ra is not None and dec is not None:
        desi_url = (
            f"{api_cfg['desi_dr10_url']}?ra={float(ra):.6f}&dec={float(dec):.6f}"
            "&layer=ls-dr10&pixscale=0.262&size=150"
        )
        try:
            d_resp = sess.get(desi_url, timeout=ext_timeout)
            time.sleep(polite_sleep)
            if d_resp.status_code == 200 and d_resp.content:
                with Image.open(io.BytesIO(d_resp.content)) as im:
                    rgb = im.convert("RGB")
                    arr = np.asarray(rgb)
                if float(np.std(arr)) > float(rep_cfg.get("desi_min_std", 1.5)):
                    desi_img = arr
                    dr10_available = True
        except Exception as exc:
            logger.debug("DESI DR10 fetch failed for %.4f, %.4f: %s", ra, dec, exc)

    return {
        "cutout_arrays": oriented_arrays,
        "wcs_info": wcs_info,
        "desi_image": desi_img,
        "dr10_available": dr10_available,
        "desi_skipped_track_b": not fetch_desi,
    }


def fetch_candidate_visuals(
    candidate: dict[str, Any],
    cfg: dict[str, Any] | None = None,
    session: requests.Session | None = None,
    fetch_desi: bool = True,
) -> dict[str, Any]:
    """Fetch 32x32 Science/Template/Difference arrays, FITS WCS orientation, and DESI DR10 host cutout."""
    arrays = fetch_cutout_arrays(candidate, cfg=cfg, session=session)
    return enrich_visuals_with_wcs_and_desi(candidate, arrays, cfg=cfg, session=session, fetch_desi=fetch_desi)
