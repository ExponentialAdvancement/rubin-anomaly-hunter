"""Deterministic hostile veto gate, SkyBoT X05 moving-object check, dipole analyzer, and ranking."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import math
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import requests

from src import DEFAULT_TNS_DB_PATH, build_retry_session, load_config
from src.ingest_fink import (
    clean_xm_value,
    enrich_visuals_with_wcs_and_desi,
    fetch_cutout_arrays,
    mjd_tai_to_jd_utc,
)
from src.store import get_skybot_cache, set_skybot_cache
from src.sync_tns import cone_match_tns

logger = logging.getLogger(__name__)


def parse_skybot_text(response_text: str) -> list[dict[str, Any]]:
    """Parse IMCCE SkyBoT -mime=text response into structured hit dicts."""
    text = (response_text or "").strip()
    if not text:
        return []
    has_flag_one = False
    headers: list[str] = []
    hits: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.lower().startswith("# flag:"):
                val = line.split(":", 1)[1].strip()
                has_flag_one = val.startswith("1")
            elif "|" in line:
                headers = [h.strip() for h in line.lstrip("#").split("|")]
            continue
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if headers and len(parts) >= len(headers):
            row = {headers[i]: parts[i] for i in range(len(headers))}
        else:
            row = {f"col_{i}": parts[i] for i in range(len(parts))}
        hits.append(row)
    if not has_flag_one and not hits:
        return []
    return hits


def _skybot_cache_key(ra: float, dec: float, mjd_tai: float, radius: float) -> tuple[str, float]:
    jd_utc = mjd_tai_to_jd_utc(mjd_tai)
    return f"{jd_utc:.4f}_{ra:.4f}_{dec:.4f}_{radius:.1f}", jd_utc


def _fetch_skybot_uncached(
    ra: float,
    dec: float,
    mjd_tai: float,
    cfg: dict[str, Any],
    session: requests.Session,
) -> tuple[str, float, float, float, float, str, list[dict[str, Any]]]:
    """Perform HTTP SkyBoT -loc=X05 query without touching SQLite (thread-safe)."""
    api_cfg = cfg["api"]
    veto_cfg = cfg["veto"]
    radius = float(veto_cfg.get("skybot_radius_arcsec", 30.0))
    cache_key, jd_utc = _skybot_cache_key(ra, dec, mjd_tai, radius)
    url = (
        f"{api_cfg['skybot_url']}?-ep={jd_utc:.6f}&-ra={ra:.6f}&-dec={dec:.6f}"
        f"&-rs={radius:.1f}&-mime=text&-loc=X05"
    )
    timeout = int(api_cfg.get("external_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    try:
        resp = session.get(url, timeout=timeout)
        time.sleep(float(api_cfg.get("polite_sleep_seconds", 0.1)))
        text = resp.text if resp.status_code == 200 else ""
    except requests.RequestException as exc:
        logger.warning("SkyBoT X05 query failed for (%.4f, %.4f): %s", ra, dec, exc)
        text = ""
    hits = parse_skybot_text(text)
    return cache_key, jd_utc, ra, dec, radius, text, hits


def query_skybot_x05(
    ra: float,
    dec: float,
    mjd_tai: float,
    cfg: dict[str, Any],
    conn: sqlite3.Connection | None = None,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Query SkyBoT at Rubin Observatory topocentric IAU code -loc=X05 with SQLite caching."""
    api_cfg = cfg["api"]
    veto_cfg = cfg["veto"]
    radius = float(veto_cfg.get("skybot_radius_arcsec", 30.0))
    cache_key, _ = _skybot_cache_key(ra, dec, mjd_tai, radius)

    if conn is not None:
        cached = get_skybot_cache(conn, cache_key)
        if cached is not None:
            return cached["parsed_hits"]

    sess = session or build_retry_session(max_retries=int(api_cfg.get("max_retries", 3)))
    cache_key, jd_utc, ra, dec, radius, text, hits = _fetch_skybot_uncached(ra, dec, mjd_tai, cfg, sess)
    if conn is not None and text is not None:
        set_skybot_cache(conn, cache_key, jd_utc, ra, dec, radius, text, hits)
    return hits


def analyze_difference_dipole(
    diff_array: np.ndarray | None,
    lobe_ratio_max: float = 0.65,
    neg_sigma_min: float = 4.0,
    max_separation_px: float = 4.0,
) -> dict[str, Any]:
    """Detect subtraction dipoles via positive/negative lobe symmetry in the Difference cutout."""
    if diff_array is None or diff_array.size == 0 or diff_array.ndim != 2:
        return {"available": False, "is_dipole": False}

    arr = np.nan_to_num(np.asarray(diff_array, dtype=float), nan=0.0)
    h, w = arr.shape
    cy, cx = h // 2, w // 2
    half_box = min(5, cy, cx)
    y0, y1 = cy - half_box, cy + half_box + 1
    x0, x1 = cx - half_box, cx + half_box + 1

    # Estimate sky noise from outer annulus outside the central 11x11 box
    mask = np.ones((h, w), dtype=bool)
    mask[y0:y1, x0:x1] = False
    sky = arr[mask] if np.any(mask) else arr.ravel()
    sky_med = float(np.median(sky))
    mad = float(np.median(np.abs(sky - sky_med)))
    sigma_sky = max(1e-6, 1.4826 * mad)

    core = arr[y0:y1, x0:x1] - sky_med
    pos_idx = np.unravel_index(int(np.argmax(core)), core.shape)
    neg_idx = np.unravel_index(int(np.argmin(core)), core.shape)
    pos_peak = float(core[pos_idx])
    neg_peak_abs = float(-core[neg_idx])
    sep_px = float(math.hypot(pos_idx[0] - neg_idx[0], pos_idx[1] - neg_idx[1]))

    lobe_ratio = (neg_peak_abs / pos_peak) if pos_peak > 1e-6 else (99.0 if neg_peak_abs > 0 else 0.0)
    neg_sigma = neg_peak_abs / sigma_sky

    is_dipole = (pos_peak <= 0.0) or (
        lobe_ratio >= lobe_ratio_max and neg_sigma >= neg_sigma_min and sep_px <= max_separation_px
    )
    return {
        "available": True,
        "is_dipole": bool(is_dipole),
        "pos_peak": round(pos_peak, 2),
        "neg_peak_abs": round(neg_peak_abs, 2),
        "sky_sigma": round(sigma_sky, 2),
        "lobe_ratio": round(lobe_ratio, 3),
        "neg_sigma": round(neg_sigma, 2),
        "lobe_sep_px": round(sep_px, 2),
    }


def _matches_simbad_reject(label: str | None, reject_tokens: list[str]) -> bool:
    if not label:
        return False
    val = str(label).strip()
    if not val or val.lower() in ("fail", "none", "unknown", "galaxy", "g"):
        return False
    for tok in reject_tokens:
        if val == tok or (len(tok) >= 2 and tok in val):
            return True
    return "*" in val


def _score_track_a_candidate(candidate: dict[str, Any], status: str) -> tuple[str, float]:
    """Assign Track A priority bucket and numeric score (multi-night always > WATCHING)."""
    phot = candidate.get("photometry", {})
    xm = candidate.get("crossmatch", {})
    tags = set(candidate.get("tags", []))

    peak_mag = candidate.get("peak_mag_ab")
    max_snr = float(candidate.get("max_snr") or 0.0)
    n_nights = int(candidate.get("n_distinct_nights") or 0)
    cats_class = xm.get("clf_cats_class")
    cats_score = float(xm.get("clf_cats_score") or 0.0)
    snn_score = float(xm.get("clf_snnSnVsOthers_score") or 0.0)
    rate = phot.get("mag_rate_per_day")
    g_minus_r = phot.get("g_minus_r")

    has_host_galaxy = bool(
        xm.get("xm_mangrove_HyperLEDA_name")
        or xm.get("xm_mangrove_2MASS_name")
        or (xm.get("xm_legacydr8_zphot") is not None and float(xm.get("xm_legacydr8_pstar") or 1.0) < 0.3)
    )
    mangrove_dist = None
    try:
        if xm.get("xm_mangrove_ang_dist") not in (None, ""):
            mangrove_dist = float(xm["xm_mangrove_ang_dist"])
    except (TypeError, ValueError):
        mangrove_dist = None

    bucket = "ANOMALY"
    bucket_bonus = 10.0

    is_hostless = "hostless_candidate" in tags or (
        not has_host_galaxy and float(xm.get("clf_elephant_kstest_template") or 0.0) > 0.0
    )
    if is_hostless and peak_mag is not None and 22.0 <= float(peak_mag) <= 24.5:
        bucket = "ORPHAN"
        bucket_bonus = 35.0
    elif ("sn_near_galaxy_candidate" in tags or has_host_galaxy) and (
        mangrove_dist is None or (0.5 <= mangrove_dist <= 4.0)
    ):
        bucket = "LENSED_GALAXY"
        bucket_bonus = 28.0
    elif cats_class == 12 or (g_minus_r is not None and g_minus_r < 0.0) or (rate is not None and abs(rate) >= 0.3):
        bucket = "FAST_BLUE"
        bucket_bonus = 25.0
    elif cats_class == 13:
        bucket = "ANOMALY"
        bucket_bonus = 22.0

    base = 100.0 if status == "NEW" else 10.0
    snr_term = min(max_snr, 80.0) * 0.25
    night_term = min(n_nights, 5) * 4.0
    ml_term = max(cats_score, snn_score) * 10.0
    nd_bonus = 5.0 if phot.get("last_non_detection") else 0.0
    score = round(base + bucket_bonus + snr_term + night_term + ml_term + nd_bonus, 2)
    return bucket, score


def _score_track_b_candidate(candidate: dict[str, Any]) -> tuple[str, float]:
    phot = candidate.get("photometry", {})
    jump = phot.get("outburst_jump_mag")
    rms = phot.get("phase_residual_rms")
    ext = phot.get("max_clean_extendedness")
    snr = float(candidate.get("max_snr") or 0.0)

    reasons = []
    score = 50.0 + min(snr, 60.0) * 0.2
    if jump is not None and jump <= -0.75:
        reasons.append("OUTBURST")
        score += min(abs(jump), 3.0) * 15.0
    if rms is not None and rms >= 0.45:
        reasons.append("PHASE_RESID")
        score += min(rms, 2.0) * 15.0
    if ext is not None and ext > 0.5:
        reasons.append("COMA_EXTENDED")
        score += ext * 12.0
    bucket = "+".join(reasons) if reasons else "SSO_ANOMALY"
    return bucket, round(score, 2)


def _evaluate_stage1_track_a(
    candidate: dict[str, Any],
    cfg: dict[str, Any],
    tns_db_path: Path | str | None,
) -> tuple[str, list[dict[str, str]], list[str]]:
    """Run deterministic Stage 1 vetoes (flags, single-night, local TNS, Gaia/VSX/SIMBAD, FP baseline)."""
    veto_cfg = cfg["veto"]
    phot = candidate["photometry"]
    xm = candidate["crossmatch"]
    detections = phot.get("detections", [])
    latest_det = detections[-1] if detections else None

    vetoes: list[dict[str, str]] = []
    watch_reasons: list[str] = []

    if phot.get("any_injected"):
        vetoes.append({"code": "RUBIN_INJECTED_FAKE", "detail": "Alert carries Rubin pixelFlags_injected*"})

    if latest_det is None or phot.get("n_clean_detections", 0) == 0:
        vetoes.append({"code": "BAD_PIXEL_FLAG", "detail": "Zero clean detections after pixel flag filtering"})
    else:
        if latest_det.get("hard_pixel_flags"):
            vetoes.append(
                {
                    "code": "BAD_PIXEL_FLAG",
                    "detail": f"Latest alert flagged: {','.join(latest_det['hard_pixel_flags'])}",
                }
            )
        if latest_det.get("is_dipole"):
            vetoes.append({"code": "SUBTRACTION_DIPOLE_FLAG", "detail": "Rubin isDipole == True"})
        if latest_det.get("is_negative") or (latest_det.get("psfFlux") is not None and latest_det["psfFlux"] <= 0):
            vetoes.append({"code": "NEGATIVE_FLUX_ALERT", "detail": "isNegative == True or non-positive psfFlux"})
        rel = latest_det.get("reliability")
        if rel is not None and float(rel) < float(veto_cfg.get("min_reliability", 0.5)):
            vetoes.append({"code": "LOW_RELIABILITY", "detail": f"reliability={rel:.3f}"})

    # Normalize crossmatch sentinels defensively
    xm_tns = clean_xm_value(xm.get("xm_tns_fullname"))
    xm_gaia_name = clean_xm_value(xm.get("xm_gaiadr3_DR3Name"))
    xm_vsx = clean_xm_value(xm.get("xm_vsx_Type"))
    xm_gcvs = clean_xm_value(xm.get("xm_gcvs_type"))
    xm_simbad = clean_xm_value(xm.get("xm_simbad_otype"))
    xm_milliquas = clean_xm_value(xm.get("xm_milliquas_type"))
    xm_spicy = clean_xm_value(xm.get("xm_spicy_class"))

    # TNS checks (Fink crossmatch + local SQLite TNS index)
    if xm_tns:
        vetoes.append({"code": "ALREADY_IN_TNS", "detail": f"Fink xm_tns_fullname={xm_tns}"})
    elif candidate.get("ra") is not None and candidate.get("dec") is not None:
        tns_hit = cone_match_tns(
            tns_db_path,
            float(candidate["ra"]),
            float(candidate["dec"]),
            radius_arcsec=float(veto_cfg.get("tns_match_radius_arcsec", 3.0)),
        )
        if tns_hit is not None:
            xm["local_tns_match"] = tns_hit
            vetoes.append(
                {
                    "code": "ALREADY_IN_TNS",
                    "detail": f"Local TNS {tns_hit['fullname']} ({tns_hit['separation_arcsec']}\")",
                }
            )

    # Gaia DR3 / VSX / GCVS / SIMBAD / Milliquas / SPICY
    plx = clean_xm_value(xm.get("xm_gaiadr3_Plx"))
    e_plx = clean_xm_value(xm.get("xm_gaiadr3_e_Plx"))
    if plx is not None and e_plx not in (None, 0.0):
        plx_snr = abs(float(plx)) / float(e_plx)
        if plx_snr > float(veto_cfg.get("gaia_parallax_snr_max", 3.0)):
            vetoes.append({"code": "GAIA_PARALLAX_STAR", "detail": f"Gaia Plx/e_Plx={plx_snr:.2f}"})

    if clean_xm_value(xm.get("xm_gaiadr3_VarFlag")) == 1:
        vetoes.append({"code": "GAIA_VARIABLE_STAR", "detail": "Gaia DR3 VarFlag == 1"})

    pstar = clean_xm_value(xm.get("xm_legacydr8_pstar"))
    if xm_gaia_name and (pstar is None or float(pstar) >= float(veto_cfg.get("legacydr8_pstar_veto", 0.95))):
        vetoes.append(
            {
                "code": "BRIGHT_STELLAR_MATCH",
                "detail": f"Gaia {xm_gaia_name} (pstar={pstar})",
            }
        )

    if xm_vsx or xm_gcvs:
        vetoes.append(
            {
                "code": "VSX_GCVS_VARIABLE",
                "detail": f"VSX={xm_vsx} GCVS={xm_gcvs}",
            }
        )

    reject_tokens = list(veto_cfg.get("simbad_reject_tokens", []))
    if _matches_simbad_reject(xm_simbad, reject_tokens):
        vetoes.append({"code": "SIMBAD_CONTAMINANT", "detail": f"SIMBAD otype={xm_simbad}"})
    if xm_milliquas:
        vetoes.append({"code": "KNOWN_QSO_MILLIQUAS", "detail": f"Milliquas={xm_milliquas}"})
    if xm_spicy:
        vetoes.append({"code": "KNOWN_YSO_SPICY", "detail": f"SPICY={xm_spicy}"})

    # Pre-discovery forced photometry persistence check
    gt3 = int(phot.get("hist_gt3sig_count") or 0)
    gt5 = int(phot.get("hist_gt5sig_count") or 0)
    rebright = phot.get("rebrightening_delta_mag")
    if gt3 >= int(veto_cfg.get("fp_hist_gt3sig_reject_count", 3)) or gt5 >= int(
        veto_cfg.get("fp_hist_gt5sig_reject_count", 2)
    ):
        if rebright is not None and float(rebright) >= float(veto_cfg.get("rebrightening_watch_delta_mag", 2.0)):
            watch_reasons.append(f"HISTORICAL_VARIABILITY_REBRIGHTENING (delta={rebright:.2f} mag)")
        else:
            vetoes.append(
                {
                    "code": "HISTORICAL_VARIABILITY",
                    "detail": f"Pre-discovery >30d forced photometry: >3sig={gt3}, >5sig={gt5}",
                }
            )

    # Persistent multi-month baseline variable / AGN check
    first_mjd = candidate.get("first_mjd")
    last_mjd = candidate.get("last_mjd")
    n_nights = int(phot.get("n_distinct_nights") or 0)
    cats_class = clean_xm_value(xm.get("clf_cats_class"))
    if first_mjd is not None and last_mjd is not None:
        baseline_days = float(last_mjd) - float(first_mjd)
        is_long_persistent = (
            baseline_days >= float(veto_cfg.get("persistent_baseline_days", 90.0))
            and n_nights >= int(veto_cfg.get("persistent_min_nights", 15))
        )
        persistent_cats = set(veto_cfg.get("persistent_cats_classes", [21, 22]))
        is_cats_persistent = (
            cats_class in persistent_cats
            and baseline_days >= float(veto_cfg.get("persistent_cats_min_days", 30.0))
        )
        if is_long_persistent or is_cats_persistent:
            if rebright is not None and float(rebright) >= float(veto_cfg.get("rebrightening_watch_delta_mag", 2.0)):
                watch_reasons.append(f"PERSISTENT_REBRIGHTENING (baseline={baseline_days:.0f}d, delta={rebright:.2f} mag)")
            else:
                vetoes.append(
                    {
                        "code": "PERSISTENT_VARIABLE_OR_AGN",
                        "detail": f"baseline={baseline_days:.1f}d, nights={n_nights}, cats={cats_class}",
                    }
                )

    # Single-night unconfirmed gate
    n_clean = int(phot.get("n_clean_detections") or 0)
    max_snr = float(phot.get("max_snr") or 0.0)
    if n_clean < int(veto_cfg.get("min_clean_detections", 2)) or n_nights < int(
        veto_cfg.get("min_distinct_nights", 2)
    ):
        if max_snr >= float(veto_cfg.get("single_night_watch_min_snr", 25.0)) and not vetoes and not watch_reasons:
            watch_reasons.append(f"SINGLE_NIGHT_WATCH (detections={n_clean}, nights={n_nights}, SNR={max_snr:.1f})")
        else:
            vetoes.append(
                {
                    "code": "SINGLE_NIGHT_UNCONFIRMED",
                    "detail": f"clean_detections={n_clean}, distinct_nights={n_nights}, max_snr={max_snr:.1f}",
                }
            )

    if vetoes:
        return "VETOED", vetoes, watch_reasons
    if watch_reasons:
        return "WATCHING", [], watch_reasons
    return "NEW", [], []


def _evaluate_stage1_track_b(candidate: dict[str, Any], cfg: dict[str, Any]) -> tuple[str, list[dict[str, str]], list[str]]:
    """Run deterministic Stage 1 checks on Track B Solar System candidates."""
    tb_cfg = cfg["track_b"]
    disc_cfg = cfg["discovery"]
    phot = candidate["photometry"]
    detections = phot.get("detections", [])
    latest_det = detections[-1] if detections else None

    vetoes: list[dict[str, str]] = []
    if phot.get("any_injected"):
        vetoes.append({"code": "RUBIN_INJECTED_FAKE", "detail": "SSO alert carries pixelFlags_injected*"})
    if latest_det is None or phot.get("n_clean_detections", 0) == 0:
        vetoes.append({"code": "BAD_PIXEL_FLAG", "detail": "Zero clean SSO detections"})
    else:
        if latest_det.get("hard_pixel_flags"):
            vetoes.append(
                {"code": "BAD_PIXEL_FLAG", "detail": f"Latest SSO flagged: {','.join(latest_det['hard_pixel_flags'])}"}
            )
        if latest_det.get("is_dipole"):
            vetoes.append({"code": "SUBTRACTION_DIPOLE_FLAG", "detail": "SSO isDipole == True"})
        if latest_det.get("is_negative") or (latest_det.get("psfFlux") is not None and latest_det["psfFlux"] <= 0):
            vetoes.append({"code": "NEGATIVE_FLUX_ALERT", "detail": "Negative or zero flux"})

    jump = phot.get("outburst_jump_mag")
    rms = phot.get("phase_residual_rms")
    ext = phot.get("max_clean_extendedness")
    snr = float(phot.get("max_snr") or 0.0)
    expected_trail = float(phot.get("expected_trail_arcsec") or 0.0)
    trail_limit = float(tb_cfg.get("assumed_psf_fwhm_arcsec", 0.9)) + float(tb_cfg.get("trailing_margin_arcsec", 1.5))

    ssoft = phot.get("ssoft") or {}
    ssoft_outlier = bool(
        ssoft.get("fit") == 0
        and ssoft.get("rms") is not None
        and (
            float(ssoft["rms"]) >= float(disc_cfg.get("ssoft_min_rms_mag", 0.45))
            or (
                ssoft.get("chi2red") is not None
                and float(ssoft["chi2red"]) >= float(disc_cfg.get("ssoft_min_chi2red", 50.0))
                and float(ssoft["rms"]) >= float(disc_cfg.get("ssoft_min_rms_with_chi2red", 0.30))
            )
        )
    )

    has_outburst = jump is not None and jump <= -float(tb_cfg.get("outburst_jump_mag", 0.75))
    has_phase_resid = (rms is not None and rms >= float(tb_cfg.get("phase_residual_rms_mag", 0.45))) or ssoft_outlier
    has_coma_ext = (
        ext is not None
        and ext > float(tb_cfg.get("extendedness_coma_threshold", 0.5))
        and snr >= float(tb_cfg.get("min_snr", 10.0))
    )
    if has_coma_ext and expected_trail >= trail_limit and not (has_outburst or has_phase_resid):
        vetoes.append(
            {
                "code": "FAST_NEO_TRAIL_NOT_COMA",
                "detail": f"extendedness={ext:.2f} explained by orbital trail={expected_trail:.2f}\"",
            }
        )
    elif not (has_outburst or has_phase_resid or has_coma_ext):
        vetoes.append(
            {
                "code": "NO_SSO_ANOMALY",
                "detail": f"jump={jump}, rms={rms}, ext={ext}, snr={snr:.1f}",
            }
        )

    if vetoes:
        return "VETOED", vetoes, []
    return "NEW", [], []


def query_simbad_tap(
    ra: float,
    dec: float,
    cfg: dict[str, Any],
    session: requests.Session,
    radius_arcsec: float | None = None,
) -> list[dict[str, Any]]:
    """Query SIMBAD TAP mirrors (CfA Harvard primary, IDIA fallback) within radius_arcsec."""
    api_cfg = cfg["api"]
    veto_cfg = cfg["veto"]
    radius = float(radius_arcsec if radius_arcsec is not None else veto_cfg.get("simbad_tap_radius_arcsec", 3.0))
    timeout = int(api_cfg.get("external_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    tap_urls = list(
        api_cfg.get(
            "simbad_tap_urls",
            [
                "https://simbad.cfa.harvard.edu/simbad/sim-tap/sync",
                "https://simbad.idia.ac.za/simbad/sim-tap/sync",
            ],
        )
    )
    adql = (
        "SELECT main_id, otype, ra, dec, "
        f"DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {float(ra):.6f}, {float(dec):.6f}))*3600.0 AS sep_arcsec "
        "FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), "
        f"CIRCLE('ICRS', {float(ra):.6f}, {float(dec):.6f}, {radius / 3600.0:.8f})) "
        "ORDER BY sep_arcsec ASC"
    )
    for tap_url in tap_urls:
        try:
            resp = session.get(
                tap_url,
                params={"request": "doQuery", "lang": "adql", "format": "json", "query": adql},
                timeout=timeout,
            )
            time.sleep(float(api_cfg.get("polite_sleep_seconds", 0.1)))
            if resp.status_code != 200:
                continue
            rows = resp.json().get("data", [])
            return [
                {
                    "main_id": str(r[0]),
                    "otype": str(r[1]),
                    "ra": float(r[2]),
                    "dec": float(r[3]),
                    "sep_arcsec": round(float(r[4]), 3),
                }
                for r in rows
                if len(r) >= 5
            ]
        except Exception as exc:
            logger.debug("SIMBAD TAP mirror %s failed for (%.4f, %.4f): %s", tap_url, ra, dec, exc)
    return []


def _check_fink_resolvers_stage2(
    candidate: dict[str, Any],
    cfg: dict[str, Any],
    session: requests.Session,
) -> list[dict[str, str]]:
    """Run Fink reverse TNS & SIMBAD resolvers (plus CfA/IDIA SIMBAD TAP fallback) on Track A survivors."""
    api_cfg = cfg["api"]
    veto_cfg = cfg["veto"]
    base_url = api_cfg["fink_base_url"].rstrip("/")
    timeout = int(api_cfg.get("external_timeout_seconds", api_cfg.get("timeout_seconds", 12)))
    polite_sleep = float(api_cfg.get("polite_sleep_seconds", 0.1))
    oid = str(candidate["primary_id"])
    xm = candidate["crossmatch"]
    vetoes: list[dict[str, str]] = []
    reject_tokens = list(veto_cfg.get("simbad_reject_tokens", []))
    simbad_resolved = False

    for res_name in ("tns", "simbad"):
        try:
            resp = session.post(
                f"{base_url}/api/v1/resolver",
                json={"resolver": res_name, "name_or_id": oid, "reverse": True},
                timeout=timeout,
            )
            time.sleep(polite_sleep)
            if resp.status_code != 200:
                continue
            rows = resp.json()
            if not isinstance(rows, list) or not rows:
                continue
            if res_name == "tns":
                tns_name = clean_xm_value(rows[0].get("f:xm_tns_fullname"))
                if tns_name:
                    xm["resolver_tns"] = rows[0]
                    vetoes.append({"code": "ALREADY_IN_TNS", "detail": f"Fink resolver TNS: {tns_name}"})
            elif res_name == "simbad":
                label = clean_xm_value(rows[0].get("f:main_label_crossmatch") or rows[0].get("f:xm_simbad_otype"))
                if label:
                    simbad_resolved = True
                    xm["resolver_simbad"] = rows[0]
                    if _matches_simbad_reject(label, reject_tokens):
                        vetoes.append({"code": "SIMBAD_CONTAMINANT", "detail": f"Fink resolver SIMBAD: {label}"})
        except Exception as exc:
            logger.debug("Fink %s reverse resolver failed for %s: %s", res_name, oid, exc)

    if not simbad_resolved and candidate.get("ra") is not None and candidate.get("dec") is not None:
        tap_hits = query_simbad_tap(float(candidate["ra"]), float(candidate["dec"]), cfg, session)
        if tap_hits:
            xm["simbad_tap_hits"] = tap_hits
            for hit in tap_hits:
                if _matches_simbad_reject(hit["otype"], reject_tokens):
                    vetoes.append(
                        {
                            "code": "SIMBAD_CONTAMINANT",
                            "detail": f"SIMBAD TAP {hit['main_id']} ({hit['otype']}, {hit['sep_arcsec']}\")",
                        }
                    )
                    break
    return vetoes


def audit_candidates(
    candidates: list[dict[str, Any]],
    cfg: dict[str, Any] | None = None,
    conn: sqlite3.Connection | None = None,
    tns_db_path: Path | str | None = None,
    session: requests.Session | None = None,
    fetch_visuals: bool = True,
) -> dict[str, Any]:
    """Run two-stage deterministic hostile veto gate, parallel Stage 2 checks, and scoring."""
    cfg = cfg or load_config()
    api_cfg = cfg["api"]
    veto_cfg = cfg["veto"]
    tns_path = tns_db_path or DEFAULT_TNS_DB_PATH
    max_stage2_a = int(veto_cfg.get("max_stage2_track_a", 30))
    max_vis_a = int(veto_cfg.get("max_visual_enrich_track_a", 20))
    max_vis_b = int(veto_cfg.get("max_visual_enrich_track_b", 8))
    workers = max(1, int(api_cfg.get("stage2_workers", 4)))

    t_s1_start = time.monotonic()
    stage1_results: list[dict[str, Any]] = []
    for cand in candidates:
        track = str(cand["track"])
        if track == "A":
            status, vetoes, watch_reasons = _evaluate_stage1_track_a(cand, cfg, tns_path)
            if status != "VETOED":
                bucket, score = _score_track_a_candidate(cand, status)
            else:
                bucket, score = "VETOED", 0.0
        else:
            status, vetoes, watch_reasons = _evaluate_stage1_track_b(cand, cfg)
            if status != "VETOED":
                bucket, score = _score_track_b_candidate(cand)
            else:
                bucket, score = "VETOED", 0.0
        cand["status"] = status
        cand["veto_reasons"] = vetoes
        cand["watch_reasons"] = watch_reasons
        cand["priority_bucket"] = bucket
        cand["priority_score"] = score
        stage1_results.append(cand)

    # Select top max_stage2_track_a Stage 1 Track A survivors for Stage 2 external checks
    track_a_survivors = sorted(
        [c for c in stage1_results if c["track"] == "A" and c["status"] != "VETOED"],
        key=lambda c: c["priority_score"],
        reverse=True,
    )
    stage2_ids = {c["candidate_id"] for c in track_a_survivors[:max_stage2_a]}
    for cand in track_a_survivors[max_stage2_a:]:
        cand["status"] = "WATCHING"
        cand["watch_reasons"] = list(cand.get("watch_reasons", [])) + ["DEFERRED_STAGE2_CAP"]
        cand["priority_score"] = round(min(float(cand["priority_score"]), 9.9), 2)
    stage1_s = round(time.monotonic() - t_s1_start, 2)

    # Pre-load SkyBoT cache on main thread (SQLite connections are never shared across threads)
    stage2_targets = [
        c for c in stage1_results if c["status"] != "VETOED" and (c["track"] == "B" or c["candidate_id"] in stage2_ids)
    ]
    sb_radius = float(veto_cfg.get("skybot_radius_arcsec", 30.0))
    skybot_cached_map: dict[str, list[dict[str, Any]] | None] = {}
    if conn is not None:
        for cand in stage2_targets:
            if cand["track"] == "A" and cand.get("ra") is not None and cand.get("dec") is not None and cand.get("last_mjd"):
                ckey, _ = _skybot_cache_key(float(cand["ra"]), float(cand["dec"]), float(cand["last_mjd"]), sb_radius)
                hit = get_skybot_cache(conn, ckey)
                skybot_cached_map[str(cand["candidate_id"])] = hit["parsed_hits"] if hit is not None else None

    thread_local = threading.local()

    def _get_thread_sessions() -> tuple[requests.Session, requests.Session]:
        if session is not None and workers == 1:
            return session, session
        if not hasattr(thread_local, "general_sess"):
            thread_local.general_sess = build_retry_session(max_retries=int(api_cfg.get("max_retries", 3)))
            thread_local.cutout_sess = build_retry_session(max_retries=int(api_cfg.get("cutout_max_retries", 1)))
        return thread_local.general_sess, thread_local.cutout_sess

    # Stage 2A: Parallel hostile checks (resolvers, SkyBoT, cutout array dipole check)
    t_s2a_start = time.monotonic()
    raw_arrays_by_cid: dict[str, dict[str, np.ndarray]] = {}
    dipole_by_cid: dict[str, dict[str, Any]] = {}
    new_skybot_rows: list[tuple[str, float, float, float, float, str, list[dict[str, Any]]]] = []

    def _run_stage2a(cand: dict[str, Any]) -> tuple[str, list[dict[str, str]], dict[str, np.ndarray], dict[str, Any], Any]:
        cid = str(cand["candidate_id"])
        gen_sess, cut_sess = _get_thread_sessions()
        vetoes: list[dict[str, str]] = []
        sb_write_row = None

        if cand["track"] == "A":
            vetoes.extend(_check_fink_resolvers_stage2(cand, cfg, gen_sess))
            if not vetoes and cand.get("ra") is not None and cand.get("dec") is not None and cand.get("last_mjd"):
                cached_hits = skybot_cached_map.get(cid)
                if cached_hits is None and conn is not None:
                    sb_write_row = _fetch_skybot_uncached(
                        float(cand["ra"]), float(cand["dec"]), float(cand["last_mjd"]), cfg, gen_sess
                    )
                    sb_hits = sb_write_row[6]
                elif cached_hits is not None:
                    sb_hits = cached_hits
                else:
                    sb_hits = query_skybot_x05(
                        float(cand["ra"]), float(cand["dec"]), float(cand["last_mjd"]), cfg, conn=None, session=gen_sess
                    )
                if sb_hits:
                    cand["crossmatch"]["skybot_hits"] = sb_hits
                    hit_desc = sb_hits[0].get("Name") or str(sb_hits[0])
                    vetoes.append({"code": "SKYBOT_SSO_MATCH", "detail": f"SkyBoT X05 match: {hit_desc}"})

        raw_arrays: dict[str, np.ndarray] = {}
        dipole_stats: dict[str, Any] = {}
        if not vetoes and fetch_visuals:
            raw_arrays = fetch_cutout_arrays(cand, cfg=cfg, session=cut_sess)
            dipole_stats = analyze_difference_dipole(
                raw_arrays.get("difference"),
                lobe_ratio_max=float(veto_cfg.get("dipole_lobe_ratio_max", 0.65)),
                neg_sigma_min=float(veto_cfg.get("dipole_neg_sigma_min", 4.0)),
                max_separation_px=float(veto_cfg.get("dipole_max_separation_px", 4.0)),
            )
            if dipole_stats.get("is_dipole"):
                vetoes.append(
                    {
                        "code": "SUBTRACTION_DIPOLE_CUTOUT",
                        "detail": (
                            f"lobe_ratio={dipole_stats.get('lobe_ratio')}, "
                            f"neg_sigma={dipole_stats.get('neg_sigma')}, "
                            f"sep={dipole_stats.get('lobe_sep_px')}px"
                        ),
                    }
                )
        return cid, vetoes, raw_arrays, dipole_stats, sb_write_row

    stage2_vetoes_by_cid: dict[str, list[dict[str, str]]] = {}
    if stage2_targets:
        if workers == 1:
            for cand in stage2_targets:
                cid, v, arrs, dip, sb_row = _run_stage2a(cand)
                stage2_vetoes_by_cid[cid] = v
                if arrs:
                    raw_arrays_by_cid[cid] = arrs
                if dip:
                    dipole_by_cid[cid] = dip
                if sb_row is not None:
                    new_skybot_rows.append(sb_row)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = [pool.submit(_run_stage2a, cand) for cand in stage2_targets]
                for fut in as_completed(futs):
                    cid, v, arrs, dip, sb_row = fut.result()
                    stage2_vetoes_by_cid[cid] = v
                    if arrs:
                        raw_arrays_by_cid[cid] = arrs
                    if dip:
                        dipole_by_cid[cid] = dip
                    if sb_row is not None:
                        new_skybot_rows.append(sb_row)

    if conn is not None and new_skybot_rows:
        for ckey, jd_utc, r_ra, r_dec, rad, txt, hits in new_skybot_rows:
            set_skybot_cache(conn, ckey, jd_utc, r_ra, r_dec, rad, txt, hits)
    stage2a_s = round(time.monotonic() - t_s2a_start, 2)

    # Apply Stage 2A outcomes and select top finalists for Stage 2B visual enrichment
    audited: list[dict[str, Any]] = []
    visuals_by_cid: dict[str, dict[str, Any]] = {}
    veto_events: list[dict[str, Any]] = []
    surviving_a: list[dict[str, Any]] = []
    surviving_b: list[dict[str, Any]] = []

    for cand in stage1_results:
        cid = str(cand["candidate_id"])
        track = str(cand["track"])
        status = cand["status"]
        vetoes = list(cand["veto_reasons"]) + stage2_vetoes_by_cid.get(cid, [])

        if cid in dipole_by_cid:
            cand["cutout_metrics"] = {"dipole": dipole_by_cid[cid]}

        if vetoes:
            status = "VETOED"
            cand["priority_bucket"] = "VETOED"
            cand["priority_score"] = 0.0
            for v in vetoes:
                veto_events.append(
                    {"candidate_id": cid, "track": track, "primary_id": str(cand["primary_id"]), "veto": v}
                )
        elif cid in stage2_vetoes_by_cid:
            if track == "A":
                surviving_a.append(cand)
            else:
                surviving_b.append(cand)

        cand["status"] = status
        cand["veto_reasons"] = vetoes
        audited.append(cand)

    # Stage 2B: Parallel FITS WCS + DESI DR10 (Track A only) enrichment capped to top finalists
    t_s2b_start = time.monotonic()
    if fetch_visuals:
        enrich_targets = (
            sorted(surviving_a, key=lambda c: c["priority_score"], reverse=True)[:max_vis_a]
            + sorted(surviving_b, key=lambda c: c["priority_score"], reverse=True)[:max_vis_b]
        )

        def _run_stage2b(cand: dict[str, Any]) -> tuple[str, dict[str, Any]]:
            cid = str(cand["candidate_id"])
            _, cut_sess = _get_thread_sessions()
            vis = enrich_visuals_with_wcs_and_desi(
                cand,
                raw_arrays_by_cid.get(cid, {}),
                cfg=cfg,
                session=cut_sess,
                fetch_desi=(cand["track"] == "A"),
            )
            return cid, vis

        if enrich_targets:
            if workers == 1:
                for cand in enrich_targets:
                    cid, vis = _run_stage2b(cand)
                    visuals_by_cid[cid] = vis
            else:
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    for cid, vis in pool.map(_run_stage2b, enrich_targets):
                        visuals_by_cid[cid] = vis

            for cand in enrich_targets:
                cid = str(cand["candidate_id"])
                vis = visuals_by_cid[cid]
                cand["cutout_metrics"] = {
                    "wcs_info": {k: v for k, v in vis["wcs_info"].items() if k != "cd"},
                    "dipole": dipole_by_cid.get(cid, {}),
                    "dr10_available": vis["dr10_available"],
                    "desi_skipped_track_b": vis.get("desi_skipped_track_b", False),
                }
    stage2b_s = round(time.monotonic() - t_s2b_start, 2)

    return {
        "candidates": audited,
        "visuals": visuals_by_cid,
        "veto_events": veto_events,
        "timings": {"stage1_s": stage1_s, "stage2a_s": stage2a_s, "stage2b_s": stage2b_s},
    }
