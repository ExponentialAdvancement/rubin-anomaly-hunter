"""Standalone HTML morning dashboard & Matplotlib asset builder.

Reads exclusively from data/rubin_watch.db (zero hardcoded science numbers)
and NEVER performs automated TNS submission.
"""

from __future__ import annotations

import argparse
import html
import logging
import sqlite3
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from astropy import units as u
from astropy.coordinates import SkyCoord

if str(Path(__file__).resolve().parent.parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import DEFAULT_DB_PATH, DEFAULT_REPORTS_DIR, load_config, setup_logging
from src.agent_triage import safe_filename_id
from src.ingest_fink import mjd_tai_to_utc_iso
from src.store import (
    fetch_latest_run,
    fetch_latest_tns_sync,
    fetch_reviews_for_candidates,
    fetch_surviving_candidates,
    fetch_veto_summary,
    init_db,
)

logger = logging.getLogger(__name__)

BAND_COLORS = {
    "u": "#7c5cff",
    "g": "#2ecc71",
    "r": "#e74c3c",
    "i": "#f39c12",
    "z": "#c0392b",
    "y": "#9b59b6",
}


def _radec_sexagesimal(ra_deg: float, dec_deg: float) -> tuple[str, str]:
    coord = SkyCoord(ra=ra_deg * u.deg, dec=dec_deg * u.deg, frame="icrs")
    ra_str = coord.ra.to_string(unit=u.hour, sep=":", precision=2, pad=True)
    dec_str = coord.dec.to_string(unit=u.deg, sep=":", precision=2, alwayssign=True, pad=True)
    return ra_str, dec_str


def render_cutout_panel(
    candidate: dict[str, Any],
    vis: dict[str, Any] | None,
    out_path: Path,
    dpi: int = 130,
) -> Path:
    """Render 4-panel horizontal strip: Science, Template, Difference (N-up E-left), DESI DR10."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays = (vis or {}).get("cutout_arrays") or {}
    cm = candidate.get("cutout_metrics") or {}
    wcs_info = (vis or {}).get("wcs_info") or cm.get("wcs_info") or {}
    dipole = cm.get("dipole") or {}
    pix_scale = float(wcs_info.get("pixel_scale_arcsec") or 0.2)

    fig, axes = plt.subplots(1, 4, figsize=(12.0, 3.2), facecolor="#11161f")
    titles = [("science", "Science"), ("template", "Template"), ("difference", "Difference")]

    for ax, (key, title) in zip(axes[:3], titles):
        ax.set_facecolor("#0b0f17")
        arr = arrays.get(key)
        if arr is not None and arr.size > 0:
            arr_clean = np.nan_to_num(arr, nan=0.0)
            if key == "difference":
                vmax = float(np.percentile(np.abs(arr_clean), 99.0)) or 1.0
                ax.imshow(arr_clean, origin="lower", cmap="coolwarm", vmin=-vmax, vmax=vmax)
                if dipole.get("available"):
                    ax.text(
                        0.03,
                        0.04,
                        f"neg/pos={dipole.get('lobe_ratio', 0):.2f}",
                        transform=ax.transAxes,
                        color="#ffffff",
                        fontsize=7.5,
                        bbox={"facecolor": "#00000088", "pad": 2, "edgecolor": "none"},
                    )
            else:
                vmin, vmax = np.percentile(arr_clean, [2.0, 99.5])
                if vmax <= vmin:
                    vmax = vmin + 1.0
                ax.imshow(arr_clean, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax)
            h, w = arr_clean.shape
            cy, cx = h / 2.0 - 0.5, w / 2.0 - 0.5
            ax.plot([cx - 3.5, cx - 1.2], [cy, cy], color="#00e5ff", lw=1.1)
            ax.plot([cx + 1.2, cx + 3.5], [cy, cy], color="#00e5ff", lw=1.1)
            ax.plot([cx, cx], [cy - 3.5, cy - 1.2], color="#00e5ff", lw=1.1)
            ax.plot([cx, cx], [cy + 1.2, cy + 3.5], color="#00e5ff", lw=1.1)
            # N-up / E-left compass and 2" scale bar on first panel
            if key == "science":
                ax.annotate("N", xy=(3.5, h - 2.5), xytext=(3.5, h - 8.0), color="#ffeb3b", fontsize=8,
                            ha="center", arrowprops={"arrowstyle": "->", "color": "#ffeb3b", "lw": 1.1})
                ax.annotate("E", xy=(8.5, h - 7.5), xytext=(3.5, h - 7.5), color="#ffeb3b", fontsize=8,
                            va="center", arrowprops={"arrowstyle": "<-", "color": "#ffeb3b", "lw": 1.1})
                bar_px = 2.0 / max(pix_scale, 0.05)
                ax.plot([w - 2.5 - bar_px, w - 2.5], [2.5, 2.5], color="#ffffff", lw=2.0)
                ax.text(w - 2.5 - bar_px / 2.0, 3.6, '2"', color="#ffffff", fontsize=7.5, ha="center")
        else:
            ax.text(0.5, 0.5, "Cutout unavailable", transform=ax.transAxes, ha="center", va="center", color="#8b949e", fontsize=9)
        ax.set_title(title, color="#e6edf3", fontsize=10, pad=5)
        ax.set_xticks([])
        ax.set_yticks([])

    ax_desi = axes[3]
    ax_desi.set_facecolor("#0b0f17")
    desi_img = (vis or {}).get("desi_image")
    if desi_img is not None:
        ax_desi.imshow(desi_img)
        dh, dw = desi_img.shape[:2]
        ax_desi.plot([dw / 2.0], [dh / 2.0], marker="+", markersize=11, color="#00e5ff", mew=1.4)
        ax_desi.set_title("DESI DR10 (39\")", color="#e6edf3", fontsize=10, pad=5)
    else:
        if candidate.get("track") == "B":
            msg = "Moving Solar System body\n(static DR10 skipped)"
            title = "Track B SSO"
        else:
            msg = "Outside DR10 footprint" if not cm.get("dr10_available") else "DR10 cached / offline"
            title = "DESI Legacy DR10"
        ax_desi.text(0.5, 0.5, msg, transform=ax_desi.transAxes, ha="center", va="center", color="#8b949e", fontsize=9)
        ax_desi.set_title(title, color="#e6edf3", fontsize=10, pad=5)
    ax_desi.set_xticks([])
    ax_desi.set_yticks([])

    fig.tight_layout(pad=0.8)
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def render_lightcurve_plot(candidate: dict[str, Any], out_path: Path, dpi: int = 130) -> Path:
    """Render two-panel lightcurve strictly from candidate photometry stored in rubin_watch.db."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    phot = candidate.get("photometry") or {}
    dets = phot.get("detections") or []
    fps = phot.get("forced_photometry") or []
    track = candidate.get("track", "A")

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.6, 4.8), sharex=True, facecolor="#11161f")
    for ax in (ax1, ax2):
        ax.set_facecolor("#0b0f17")
        ax.tick_params(colors="#c9d1d9", labelsize=8.5)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.grid(color="#21262d", linestyle="--", linewidth=0.6, alpha=0.8)

    if track == "A":
        # Top: difference flux (nJy)
        ax1.axhline(0.0, color="#6e7681", ls="--", lw=1.0)
        if fps:
            for band in sorted(set(fp["band"] for fp in fps if fp.get("band"))):
                pts = [fp for fp in fps if fp.get("band") == band and fp.get("psfFlux") is not None]
                if not pts:
                    continue
                ax1.errorbar(
                    [p["mjd_tai"] for p in pts],
                    [p["psfFlux"] for p in pts],
                    yerr=[p.get("psfFluxErr") or 0.0 for p in pts],
                    fmt="s",
                    ms=3.5,
                    alpha=0.45,
                    color=BAND_COLORS.get(band, "#58a6ff"),
                    label=f"FP {band}",
                )
        for band in sorted(set(d["band"] for d in dets if d.get("band"))):
            pts = [d for d in dets if d.get("band") == band and d.get("psfFlux") is not None]
            if not pts:
                continue
            ax1.errorbar(
                [p["mjd_tai"] for p in pts],
                [p["psfFlux"] for p in pts],
                yerr=[p.get("psfFluxErr") or 0.0 for p in pts],
                fmt="o",
                ms=5.5,
                color=BAND_COLORS.get(band, "#58a6ff"),
                label=f"Det {band}",
            )
        ax1.set_ylabel("psfFlux (nJy)", color="#e6edf3", fontsize=9)
        ax1.legend(loc="upper left", ncol=4, fontsize=7, facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

        # Bottom: AB mag + forced photometry 5-sigma non-detection upper limits
        for band in sorted(set([d["band"] for d in dets if d.get("band")] + [f["band"] for f in fps if f.get("band")])):
            col = BAND_COLORS.get(band, "#58a6ff")
            det_pts = [d for d in dets if d.get("band") == band and d.get("mag_ab") is not None]
            if det_pts:
                ax2.errorbar(
                    [p["mjd_tai"] for p in det_pts],
                    [p["mag_ab"] for p in det_pts],
                    yerr=[p.get("mag_err") or 0.0 for p in det_pts],
                    fmt="o",
                    ms=5.5,
                    color=col,
                )
            nd_pts = [
                fp
                for fp in fps
                if fp.get("band") == band
                and (fp.get("flux_snr") is None or fp["flux_snr"] < 3.0)
                and fp.get("limit_5sig") is not None
            ]
            if nd_pts:
                ax2.scatter(
                    [p["mjd_tai"] for p in nd_pts],
                    [p["limit_5sig"] for p in nd_pts],
                    marker="v",
                    s=26,
                    alpha=0.65,
                    color=col,
                )
        ax2.invert_yaxis()
        ax2.set_ylabel("AB mag (5σ lim ▼)", color="#e6edf3", fontsize=9)
    else:
        # Track B: observed m_AB vs ephVmag + extendedness/residual
        for band in sorted(set(d["band"] for d in dets if d.get("band"))):
            pts = [d for d in dets if d.get("band") == band and d.get("mag_ab") is not None]
            if pts:
                ax1.errorbar(
                    [p["mjd_tai"] for p in pts],
                    [p["mag_ab"] for p in pts],
                    yerr=[p.get("mag_err") or 0.0 for p in pts],
                    fmt="o",
                    ms=5.5,
                    color=BAND_COLORS.get(band, "#58a6ff"),
                    label=f"Obs {band}",
                )
        eph_pts = [d for d in dets if d.get("ephVmag") is not None]
        if eph_pts:
            ax1.plot([p["mjd_tai"] for p in eph_pts], [p["ephVmag"] for p in eph_pts], "--", color="#ffeb3b", label="ephVmag")
        ax1.invert_yaxis()
        ax1.set_ylabel("AB mag / Vpred", color="#e6edf3", fontsize=9)
        ax1.legend(loc="best", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

        ext_pts = [d for d in dets if d.get("extendedness") is not None]
        if ext_pts:
            ax2.plot([p["mjd_tai"] for p in ext_pts], [p["extendedness"] for p in ext_pts], "o-", color="#58a6ff", ms=4.5, label="extendedness")
            ax2.axhline(0.5, color="#f85149", ls=":", lw=1.0, label="coma threshold 0.5")
        ax2.set_ylim(-0.05, 1.08)
        ax2.set_ylabel("Extendedness", color="#e6edf3", fontsize=9)
        ax2.legend(loc="best", fontsize=7.5, facecolor="#161b22", edgecolor="#30363d", labelcolor="#c9d1d9")

    ax2.set_xlabel("MJD (TAI)", color="#e6edf3", fontsize=9)
    fig.suptitle(f"{candidate['candidate_id']}  ({candidate.get('priority_bucket', '')})", color="#f0f6fc", fontsize=10.5)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=dpi, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _fmt_num(val: Any, fmt: str = ".2f", fallback: str = "—") -> str:
    if val is None:
        return fallback
    try:
        return format(float(val), fmt)
    except (TypeError, ValueError):
        return fallback


def _latest_role_verdict(reviews: list[dict[str, Any]], role: str | None = None) -> str | None:
    """Return the most recent verdict for a candidate (optionally filtered by reviewer_role)."""
    for rev in reviews:
        if role is None or rev.get("reviewer_role") == role:
            return str(rev.get("verdict") or "").upper() or None
    return None


def _verdict_sort_key(cand: dict[str, Any], reviews_map: dict[str, list[dict[str, Any]]]) -> tuple[int, float]:
    """Rank KEEP -> WATCH -> unreviewed -> REJECT, breaking ties by priority_score DESC."""
    revs = reviews_map.get(cand["candidate_id"], [])
    verdict = _latest_role_verdict(revs, "orchestrator") or _latest_role_verdict(revs)
    rank_map = {"KEEP": 0, "WATCH": 1, None: 2, "REJECT": 3}
    return (rank_map.get(verdict, 2), -float(cand.get("priority_score") or 0.0))


def _build_tns_draft_rows(
    track_a: list[dict[str, Any]],
    reviews_map: dict[str, list[dict[str, Any]]] | None = None,
) -> tuple[list[dict[str, Any]], int, bool]:
    """Build human-review TNS draft rows (restricted to KEEP-only whenever agent verdicts exist)."""
    has_any_reviews = bool(reviews_map and any(reviews_map.values()))
    drafts: list[dict[str, Any]] = []
    held_back_count = 0
    for cand in track_a:
        if cand["status"] != "NEW" or int(cand.get("n_distinct_nights") or 0) < 2:
            continue
        if has_any_reviews:
            revs = (reviews_map or {}).get(cand["candidate_id"], [])
            verdict = _latest_role_verdict(revs, "orchestrator") or _latest_role_verdict(revs, "skeptic_subagent")
            if verdict != "KEEP":
                held_back_count += 1
                continue
        ra = cand.get("ra")
        dec = cand.get("dec")
        if ra is None or dec is None:
            continue
        ra_hms, dec_dms = _radec_sexagesimal(float(ra), float(dec))
        phot = cand.get("photometry") or {}
        dets = [d for d in (phot.get("detections") or []) if d.get("is_clean") and d.get("mag_ab") is not None]
        disc_det = dets[0] if dets else None
        nd = phot.get("last_non_detection")
        nd_str = (
            f"{nd['utc']} ({nd['band']} > {nd['limit_5sig']:.2f} [5σ] / {nd['limit_3sig']:.2f} [3σ])"
            if nd
            else "No prior Fink FP (TNS Archival info: Other — DESI DR10 + Rubin Template)"
        )
        remarks = (
            f"Fink LSST broker ({','.join(cand.get('tags', []))}); "
            f"clean_det={cand.get('n_clean_detections')}, nights={cand.get('n_distinct_nights')}, "
            f"max_SNR={_fmt_num(cand.get('max_snr'), '.1f')}; "
            f"last_flux={_fmt_num(phot.get('last_flux_njy'), '.1f')}±{_fmt_num(phot.get('last_flux_err_njy'), '.1f')} nJy"
        )
        drafts.append(
            {
                "candidate_id": cand["candidate_id"],
                "internal_name": f"LSST-AP-DO-{cand['primary_id']}",
                "ra_deg": f"{float(ra):.6f}",
                "dec_deg": f"{float(dec):.6f}",
                "ra_hms": ra_hms,
                "dec_dms": dec_dms,
                "discovery_utc": disc_det["utc"] if disc_det else mjd_tai_to_utc_iso(cand.get("first_mjd")),
                "mag": _fmt_num(disc_det["mag_ab"] if disc_det else cand.get("last_mag_ab"), ".3f"),
                "mag_err": _fmt_num(disc_det["mag_err"] if disc_det else phot.get("last_mag_err"), ".3f"),
                "filter": (disc_det["band"] if disc_det else cand.get("last_band")) or "?",
                "last_nd": nd_str,
                "remarks": remarks,
            }
        )
    return drafts, held_back_count, has_any_reviews


def _render_candidate_card(
    cand: dict[str, Any],
    reviews: list[dict[str, Any]],
    assets_ok: bool,
    simbad_web_url: str = "https://simbad.cfa.harvard.edu/simbad/sim-coo",
) -> str:
    cid = html.escape(cand["candidate_id"])
    pid = html.escape(str(cand["primary_id"]))
    track = cand["track"]
    ra = cand.get("ra")
    dec = cand.get("dec")
    ra_hms, dec_dms = _radec_sexagesimal(float(ra), float(dec)) if (ra is not None and dec is not None) else ("—", "—")
    phot = cand.get("photometry") or {}
    xm = cand.get("crossmatch") or {}
    cm = cand.get("cutout_metrics") or {}
    nd = phot.get("last_non_detection")

    status_cls = "badge-new" if cand["status"] == "NEW" else "badge-watch"
    tags_html = " ".join(f"<span class='tag'>{html.escape(t)}</span>" for t in cand.get("tags", []))
    watch_html = "".join(f"<div class='warn-box'>{html.escape(w)}</div>" for w in cand.get("watch_reasons", []))

    if track == "A":
        portal_url = f"https://lsst.fink-portal.org/{pid}"
        ext_links = (
            f"<a href='{portal_url}' target='_blank' rel='noopener'>Fink LSST</a> · "
            f"<a href='https://www.legacysurvey.org/viewer?ra={ra:.6f}&dec={dec:.6f}&layer=ls-dr10&zoom=15' target='_blank' rel='noopener'>DESI DR10</a> · "
            f"<a href='https://aladin.cds.unistra.fr/AladinLite/?target={ra:.6f}%20{dec:.6f}&fov=0.05' target='_blank' rel='noopener'>Aladin</a> · "
            f"<a href='https://www.wis-tns.org/search?ra={ra:.5f}&decl={dec:.5f}&radius=10&coords_unit=arcsec' target='_blank' rel='noopener'>TNS</a> · "
            f"<a href='{html.escape(simbad_web_url)}?Coord={ra:.6f}+{dec:+.6f}&Radius=15&Radius.unit=arcsec' target='_blank' rel='noopener'>SIMBAD</a>"
        )
        nd_text = (
            f"{nd['utc']} ({nd['band']} > {nd['limit_5sig']:.2f} [5σ] / {nd['limit_3sig']:.2f} [3σ], SNR={nd['flux_snr']})"
            if nd
            else "None prior to discovery"
        )
        metrics_html = f"""
        <div class='metrics-grid'>
          <div><span>Latest Mag</span><strong>{_fmt_num(cand.get('last_mag_ab'))} ({html.escape(str(cand.get('last_band') or '—'))})</strong></div>
          <div><span>Peak Mag</span><strong>{_fmt_num(cand.get('peak_mag_ab'))}</strong></div>
          <div><span>Max SNR</span><strong>{_fmt_num(cand.get('max_snr'), '.1f')}</strong></div>
          <div><span>Detections / Nights</span><strong>{cand.get('n_clean_detections', 0)} / {cand.get('n_distinct_nights', 0)}</strong></div>
          <div><span>Rate (mag/d)</span><strong>{_fmt_num(phot.get('mag_rate_per_day'), '+.2f')}</strong></div>
          <div><span>g − r</span><strong>{_fmt_num(phot.get('g_minus_r'), '+.2f')}</strong></div>
          <div><span>CATS / SNN</span><strong>{html.escape(str(xm.get('clf_cats_class', '—')))} ({_fmt_num(xm.get('clf_cats_score'))}) / {_fmt_num(xm.get('clf_snnSnVsOthers_score'))}</strong></div>
          <div><span>Dipole Ratio</span><strong>{_fmt_num((cm.get('dipole') or {}).get('lobe_ratio'), '.2f')}</strong></div>
        </div>
        <div class='subline'><strong>Last Non-Det:</strong> {html.escape(nd_text)}</div>
        """
    else:
        desig = html.escape(str(cand.get("ss_designation") or pid))
        portal_url = f"https://lsst.fink-portal.org/sso/{desig.replace(' ', '%20')}"
        ext_links = (
            f"<a href='{portal_url}' target='_blank' rel='noopener'>Fink SSO</a> · "
            f"<a href='https://minorplanetcenter.net/db_search/show_object?object_id={desig.replace(' ', '+')}' target='_blank' rel='noopener'>MPC</a>"
        )
        ssoft = phot.get("ssoft") or {}
        metrics_html = f"""
        <div class='metrics-grid'>
          <div><span>Designation</span><strong>{desig}</strong></div>
          <div><span>Latest Mag</span><strong>{_fmt_num(cand.get('last_mag_ab'))} ({html.escape(str(cand.get('last_band') or '—'))})</strong></div>
          <div><span>Outburst Δmag</span><strong>{_fmt_num(phot.get('outburst_jump_mag'), '+.2f')}</strong></div>
          <div><span>Phase RMS</span><strong>{_fmt_num(phot.get('phase_residual_rms'), '.2f')}</strong></div>
          <div><span>Extendedness</span><strong>{_fmt_num(phot.get('max_clean_extendedness'), '.2f')}</strong></div>
          <div><span>Exp. Trail</span><strong>{_fmt_num(phot.get('expected_trail_arcsec'), '.2f')}&quot;</strong></div>
          <div><span>SSoFT χ²red</span><strong>{_fmt_num(ssoft.get('chi2red'), '.1f')}</strong></div>
          <div><span>Max SNR</span><strong>{_fmt_num(cand.get('max_snr'), '.1f')}</strong></div>
        </div>
        """

    panel_rel = cm.get("panel_path")
    lc_rel = cm.get("lc_path")
    imgs_html = ""
    if assets_ok and (panel_rel or lc_rel):
        p_img = f"<img src='{html.escape(panel_rel)}' alt='Cutouts {cid}' loading='lazy'/>" if panel_rel else ""
        l_img = f"<img src='{html.escape(lc_rel)}' alt='Lightcurve {cid}' loading='lazy'/>" if lc_rel else ""
        imgs_html = f"<div class='plots-wrap'>{p_img}{l_img}</div>"

    reviews_html = ""
    if reviews:
        items = []
        for rev in reviews:
            contra = rev.get("contradictions") or []
            c_html = "".join(f"<div class='contra'>CONTRADICTION: {html.escape(c)}</div>" for c in contra)
            items.append(
                f"<div class='review-box'><strong>{html.escape(rev['reviewer_role'])}</strong> "
                f"({html.escape(str(rev.get('model_name') or ''))}): "
                f"<span class='badge'>{html.escape(rev['verdict'])} ({rev['confidence']:.2f})</span> "
                f"— {html.escape(rev.get('physical_hypothesis', ''))}{c_html}</div>"
            )
        reviews_html = "".join(items)

    return f"""
    <article class='card'>
      <div class='card-head'>
        <div>
          <span class='badge {status_cls}'>{html.escape(cand['status'])}</span>
          <span class='badge badge-bucket'>{html.escape(str(cand.get('priority_bucket') or ''))} · {float(cand.get('priority_score') or 0):.1f}</span>
          <h3>{cid}</h3>
          <div class='coords'>RA/Dec: {ra:.5f}, {dec:.5f} ({ra_hms} {dec_dms}) · First: {html.escape(mjd_tai_to_utc_iso(cand.get('first_mjd')))} · Last: {html.escape(mjd_tai_to_utc_iso(cand.get('last_mjd')))}</div>
          <div class='tags-row'>{tags_html}</div>
        </div>
        <div class='links'>{ext_links}</div>
      </div>
      {watch_html}
      {metrics_html}
      {imgs_html}
      {reviews_html}
    </article>
    """


def build_digest(
    conn: sqlite3.Connection,
    cfg: dict[str, Any] | None = None,
    run_id: str | None = None,
    report_date: str | None = None,
    visuals_by_cid: dict[str, dict[str, Any]] | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Generate PNG assets and standalone HTML morning dashboard strictly from rubin_watch.db."""
    cfg = cfg or load_config()
    rep_cfg = cfg["reporting"]
    dpi = int(rep_cfg.get("dpi", 130))
    rep_dir = Path(reports_dir or DEFAULT_REPORTS_DIR)
    rep_dir.mkdir(parents=True, exist_ok=True)

    run_row = fetch_latest_run(conn, run_id=run_id)
    target_run_id = run_row["run_id"] if run_row else "no_run"
    date_str = report_date or datetime.now(timezone.utc).strftime("%Y-%m-%d")
    assets_dir = rep_dir / "assets" / date_str
    assets_dir.mkdir(parents=True, exist_ok=True)

    all_track_a = fetch_surviving_candidates(conn, track="A")
    all_track_b = fetch_surviving_candidates(conn, track="B")
    reviews_map = fetch_reviews_for_candidates(
        conn, [c["candidate_id"] for c in (all_track_a + all_track_b)]
    )
    if any(reviews_map.values()):
        all_track_a = sorted(all_track_a, key=lambda c: _verdict_sort_key(c, reviews_map))
        all_track_b = sorted(all_track_b, key=lambda c: _verdict_sort_key(c, reviews_map))

    track_a = all_track_a[: int(rep_cfg.get("max_track_a_cards", 15))]
    track_b = all_track_b[: int(rep_cfg.get("max_track_b_cards", 8))]
    all_displayed = track_a + track_b

    # Render PNG assets from DB photometry + in-memory cutout arrays (updating paths in DB)
    for cand in all_displayed:
        cid = cand["candidate_id"]
        safe_id = safe_filename_id(cid)
        panel_file = assets_dir / f"{safe_id}_panel.png"
        lc_file = assets_dir / f"{safe_id}_lc.png"
        vis = (visuals_by_cid or {}).get(cid)
        if vis is not None or not panel_file.exists():
            render_cutout_panel(cand, vis, panel_file, dpi=dpi)
        render_lightcurve_plot(cand, lc_file, dpi=dpi)

        cm = dict(cand.get("cutout_metrics") or {})
        cm["panel_path"] = f"assets/{date_str}/{panel_file.name}"
        cm["lc_path"] = f"assets/{date_str}/{lc_file.name}"
        cand["cutout_metrics"] = cm
        conn.execute(
            "UPDATE candidates SET cutout_metrics_json = ? WHERE candidate_id = ?",
            (json_dumps(cm), cid),
        )
    conn.commit()

    veto_rows = fetch_veto_summary(conn, target_run_id) if run_row else []
    tns_sync = fetch_latest_tns_sync(conn)
    tns_drafts, tns_held_back, is_keep_filtered = _build_tns_draft_rows(track_a, reviews_map=reviews_map)
    simbad_web_url = str(cfg["api"].get("simbad_web_url", "https://simbad.cfa.harvard.edu/simbad/sim-coo"))

    has_reviews = any(reviews_map.values()) or bool(
        run_row
        and conn.execute("SELECT COUNT(*) FROM agent_reviews WHERE run_id = ?", (target_run_id,)).fetchone()[0] > 0
    )
    det_only = (bool(run_row["deterministic_only"]) if run_row else True) and not has_reviews
    run_mode_badge = (
        "ZERO-TOKEN DETERMINISTIC RUN"
        if det_only
        else "AGENT-AUDITED RUN (8 SKEPTICS + ORCHESTRATOR)"
    )
    tns_info = (
        f"TNS local cache: {tns_sync['total_rows']:,} objs ({tns_sync['deltas_applied']} hourly deltas, synced {tns_sync['synced_at']})"
        if tns_sync
        else "TNS local cache: not yet synced"
    )

    veto_table_rows = "".join(
        f"<tr><td>Track {html.escape(r['track'])}</td><td><code>{html.escape(r['reason_code'])}</code></td><td>{r['cnt']}</td></tr>"
        for r in veto_rows
    ) or "<tr><td colspan='3'>No vetoes logged in this run.</td></tr>"

    track_a_html = "".join(
        _render_candidate_card(c, reviews_map.get(c["candidate_id"], []), assets_ok=True, simbad_web_url=simbad_web_url)
        for c in track_a
    ) or "<p class='empty'>No surviving Track A candidates in this window.</p>"

    track_b_html = "".join(
        _render_candidate_card(c, reviews_map.get(c["candidate_id"], []), assets_ok=True, simbad_web_url=simbad_web_url)
        for c in track_b
    ) or "<p class='empty'>No surviving Track B Solar System anomalies in this window.</p>"

    tns_scope_note = (
        f"Filtered strictly to <strong>KEEP-audited candidates only ({len(tns_drafts)})</strong>; "
        f"{tns_held_back} WATCH/REJECT/unaudited candidates held back. Zero automated TNS POSTs exist."
        if is_keep_filtered
        else "Unaudited deterministic shortlist (multi-night NEW Track A finalists; run manual agent audit before reporting). Zero automated TNS POSTs exist."
    )

    tns_rows_html = "".join(
        f"<tr><td>{html.escape(d['internal_name'])}</td><td>{d['ra_hms']} ({d['ra_deg']})</td>"
        f"<td>{d['dec_dms']} ({d['dec_deg']})</td><td>{html.escape(d['discovery_utc'])}</td>"
        f"<td>{d['mag']} ± {d['mag_err']} ({html.escape(d['filter'])})</td>"
        f"<td>{html.escape(d['last_nd'])}</td><td>{html.escape(d['remarks'])}</td></tr>"
        for d in tns_drafts
    ) or "<tr><td colspan='7'>No multi-night NEW Track A finalists eligible for manual TNS drafting.</td></tr>"

    tsv_payload = "\n".join(
        "\t".join(
            [
                d["internal_name"],
                d["ra_deg"],
                d["dec_deg"],
                d["discovery_utc"],
                d["mag"],
                d["mag_err"],
                d["filter"],
                d["last_nd"],
                d["remarks"],
            ]
        )
        for d in tns_drafts
    )

    past_digests = sorted(
        [p.name for p in rep_dir.glob("*_digest.html") if p.name != "latest_digest.html"],
        reverse=True,
    )
    archive_links = " · ".join(f"<a href='{html.escape(name)}'>{html.escape(name)}</a>" for name in past_digests[:14])

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Rubin Anomaly Hunter — {html.escape(date_str)}</title>
<style>
  :root {{ color-scheme: dark; --bg:#0d1117; --card:#161b22; --border:#30363d; --text:#e6edf3; --muted:#8b949e; --accent:#58a6ff; --ok:#2ea043; --warn:#d29922; --bad:#f85149; }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; padding: 18px; background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; line-height: 1.45; }}
  header, main, footer {{ max-width: 1280px; margin: 0 auto; }}
  .banners {{ display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }}
  .pill {{ padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 700; letter-spacing: .03em; }}
  .pill-zero {{ background: #1f6feb33; color: #79c0ff; border: 1px solid #388bfd; }}
  .pill-tns {{ background: #f8514922; color: #ff7b72; border: 1px solid #f85149; }}
  .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 10px; margin: 14px 0; }}
  .kpi {{ background: var(--card); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }}
  .kpi span {{ display: block; font-size: 12px; color: var(--muted); }}
  .kpi strong {{ font-size: 20px; }}
  h2 {{ margin-top: 26px; border-bottom: 1px solid var(--border); padding-bottom: 6px; }}
  .card {{ background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px; margin-bottom: 16px; }}
  .card-head {{ display: flex; flex-wrap: wrap; justify-content: space-between; gap: 10px; }}
  .card h3 {{ margin: 6px 0 4px; font-size: 17px; }}
  .coords, .subline, .meta {{ font-size: 12.5px; color: var(--muted); }}
  .links a {{ color: var(--accent); text-decoration: none; font-size: 13px; }}
  .badge {{ display: inline-block; padding: 2px 8px; border-radius: 6px; font-size: 11.5px; font-weight: 700; margin-right: 6px; }}
  .badge-new {{ background: #2ea04333; color: #56d364; border: 1px solid #2ea043; }}
  .badge-watch {{ background: #d2992233; color: #e3b341; border: 1px solid #d29922; }}
  .badge-bucket {{ background: #30363d; color: var(--text); }}
  .tag {{ display: inline-block; background: #21262d; border: 1px solid var(--border); border-radius: 4px; padding: 1px 6px; font-size: 11px; margin: 4px 4px 0 0; color: #c9d1d9; }}
  .metrics-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 8px; margin: 10px 0; }}
  .metrics-grid div {{ background: #0d1117; border: 1px solid #21262d; border-radius: 6px; padding: 6px 8px; }}
  .metrics-grid span {{ display: block; font-size: 11px; color: var(--muted); }}
  .plots-wrap {{ display: grid; grid-template-columns: 1.35fr 1fr; gap: 10px; margin-top: 10px; align-items: start; }}
  .plots-wrap img {{ width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--border); background: #0b0f17; }}
  @media (max-width: 900px) {{ .plots-wrap {{ grid-template-columns: 1fr; }} }}
  .warn-box {{ background: #d2992222; border-left: 3px solid var(--warn); padding: 6px 10px; margin: 8px 0; font-size: 12.5px; color: #e3b341; }}
  .review-box {{ margin-top: 10px; padding: 8px 10px; border-radius: 6px; background: #0d1117; border: 1px solid var(--border); font-size: 13px; }}
  .contra {{ color: #ff7b72; font-weight: 700; margin-top: 4px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; background: var(--card); }}
  th, td {{ border: 1px solid var(--border); padding: 6px 8px; text-align: left; vertical-align: top; }}
  th {{ background: #21262d; }}
  button {{ background: #238636; color: #fff; border: none; padding: 7px 12px; border-radius: 6px; font-weight: 600; cursor: pointer; }}
  button:hover {{ background: #2ea043; }}
  .empty {{ color: var(--muted); font-style: italic; }}
</style>
</head>
<body>
<header>
  <div class="banners">
    <span class="pill pill-zero">{run_mode_badge}</span>
    <span class="pill pill-tns">NO AUTOMATED TNS SUBMISSION — MANUAL HUMAN INSPECTION ONLY</span>
  </div>
  <h1>Vera C. Rubin (LSST) Anomaly Hunter — {html.escape(date_str)}</h1>
  <div class="meta">
    Run ID: <code>{html.escape(target_run_id)}</code> · Lookback: {run_row['lookback_hours'] if run_row else 0}h ·
    Status: <strong>{html.escape(run_row['status'] if run_row else 'N/A')}</strong> · {html.escape(tns_info)}
  </div>
  <section class="kpis">
    <div class="kpi"><span>Track A Raw Alerts</span><strong>{run_row['total_track_a_raw'] if run_row else 0}</strong></div>
    <div class="kpi"><span>Track A Dedup Objects</span><strong>{run_row['total_track_a_dedup'] if run_row else 0}</strong></div>
    <div class="kpi"><span>Track A Survivors</span><strong>{len(track_a)}</strong></div>
    <div class="kpi"><span>Track B Raw SSOs</span><strong>{run_row['total_track_b_raw'] if run_row else 0}</strong></div>
    <div class="kpi"><span>Track B Survivors</span><strong>{len(track_b)}</strong></div>
    <div class="kpi"><span>Hard Vetoed</span><strong>{run_row['vetoed_count'] if run_row else 0}</strong></div>
  </section>
</header>
<main>
  <h2>Track A — Extragalactic &amp; Unknown Transients</h2>
  {track_a_html}

  <h2>Track B — Solar System Anomalies</h2>
  {track_b_html}

  <h2>Human-Review TNS Draft Table (Manual Inspection Only)</h2>
  <p class="meta">{tns_scope_note}</p>
  <button onclick="copyTnsTsv()">Copy TNS TSV</button>
  <span id="copyStatus" class="meta" style="margin-left:8px;"></span>
  <div style="overflow-x:auto;">
    <table>
      <thead>
        <tr><th>Internal Name</th><th>RA (hms / deg)</th><th>Dec (dms / deg)</th><th>Discovery UTC</th><th>Mag ± Err (Band)</th><th>Last Non-Detection</th><th>Remarks</th></tr>
      </thead>
      <tbody>{tns_rows_html}</tbody>
    </table>
  </div>

  <h2>Hostile Veto Gate Audit Log</h2>
  <table>
    <thead><tr><th>Track</th><th>Veto Reason Code</th><th>Count</th></tr></thead>
    <tbody>{veto_table_rows}</tbody>
  </table>
</main>
<footer style="margin-top:24px; padding-top:12px; border-top:1px solid var(--border);">
  <div class="meta">Archive: {archive_links}</div>
</footer>
<textarea id="tnsTsvData" style="position:absolute;left:-9999px;">{html.escape(tsv_payload)}</textarea>
<script>
function copyTnsTsv() {{
  const el = document.getElementById('tnsTsvData');
  navigator.clipboard.writeText(el.value).then(() => {{
    document.getElementById('copyStatus').textContent = 'Copied TSV to clipboard.';
  }});
}}
</script>
</body>
</html>
"""

    dated_path = rep_dir / f"{date_str}_digest.html"
    latest_path = rep_dir / "latest_digest.html"
    index_path = rep_dir / "index.html"
    for p in (dated_path, latest_path, index_path):
        p.write_text(html_doc, encoding="utf-8")

    logger.info("Rendered morning digest to %s, %s, %s", dated_path, latest_path, index_path)
    return {
        "dated_path": str(dated_path),
        "latest_path": str(latest_path),
        "index_path": str(index_path),
        "track_a_cards": len(track_a),
        "track_b_cards": len(track_b),
        "tns_draft_count": len(tns_drafts),
    }


def json_dumps(obj: Any) -> str:
    import json

    return json.dumps(obj)


def main() -> None:
    setup_logging()
    parser = argparse.ArgumentParser(description="Build standalone HTML morning digest strictly from rubin_watch.db.")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--date", default=None)
    args = parser.parse_args()

    cfg = load_config()
    conn = init_db(DEFAULT_DB_PATH)
    try:
        out = build_digest(conn, cfg=cfg, run_id=args.run_id, report_date=args.date)
        print(out)
    finally:
        conn.close()


if __name__ == "__main__":
    main()
