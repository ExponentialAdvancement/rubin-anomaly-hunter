"""Deterministic unit tests for rubin-anomaly-hunter."""

from __future__ import annotations

import io
import json
import math
import zipfile
from pathlib import Path

from astropy.io import fits
import numpy as np

from src import load_config
from src.agent_triage import detect_contradictions, prepare_agent_bundles
from src.ingest_fink import (
    _summarize_track_b_sso,
    _wcs_orientation_from_fits,
    chile_night_id,
    flux_limits_ab,
    flux_to_ab_mag,
)
from src.schema_sync import discover_bad_pixel_flags
from src.store import init_db, upsert_candidate
from src.sync_tns import cone_match_tns, init_tns_cache_db, load_tns_zip_into_db
from src.veto_auditor import analyze_difference_dipole, audit_candidates, parse_skybot_text


def test_flux_to_ab_mag_and_limits() -> None:
    mag, merr = flux_to_ab_mag(10000.0, 200.0)
    assert mag == 21.4
    assert merr is not None and abs(merr - 0.0217) < 0.001

    assert flux_to_ab_mag(0.0, 100.0) == (None, None)
    assert flux_to_ab_mag(-500.0, 100.0) == (None, None)

    lim3, lim5 = flux_limits_ab(100.0)
    assert lim3 is not None and lim5 is not None
    assert abs(lim3 - (31.4 - 2.5 * math.log10(300.0))) < 1e-2
    assert abs(lim5 - (31.4 - 2.5 * math.log10(500.0))) < 1e-2
    assert flux_limits_ab(0.0) == (None, None)


def test_chile_night_id_boundary() -> None:
    # 02:00 UTC and 08:00 UTC on the same Chilean night fall in the same integer night ID
    # MJD 61383.083 (02:00 UTC) and MJD 61383.333 (08:00 UTC) -> both floor(mjd - 0.5) == 61382
    assert chile_night_id(61383.083) == 61382
    assert chile_night_id(61383.333) == 61382
    # Next Chilean night (02:00 UTC next day) -> 61383
    assert chile_night_id(61384.083) == 61383


def test_tns_zip_parsing_and_cone_match(tmp_path: Path) -> None:
    csv_body = (
        "2026-12-10 00:00:00 - 01:00:00\n"
        '"objid","name_prefix","name","ra","declination","redshift","type","discoverydate","reporting_group"\n'
        '"228130","AT","2026amvh","53.298458","32.043389","","","2026-12-09","XOSS"\n'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tns_public_objects_01.csv", csv_body)

    tns_db = tmp_path / "tns_cache.db"
    conn = init_tns_cache_db(tns_db)
    loaded = load_tns_zip_into_db(conn, buf.getvalue(), replace_all=True)
    conn.close()
    assert loaded == 1

    hit = cone_match_tns(tns_db, 53.298600, 32.043500, radius_arcsec=3.0)
    assert hit is not None
    assert hit["fullname"] == "AT 2026amvh"
    assert hit["separation_arcsec"] <= 3.0

    miss = cone_match_tns(tns_db, 53.310000, 32.043500, radius_arcsec=3.0)
    assert miss is None


def test_skybot_text_parser() -> None:
    empty_hits = parse_skybot_text("   \n")
    assert empty_hits == []

    sample = (
        "# Flag: 1\n"
        "# Ticket: 12345\n"
        "# Num | Name | RA(h) | DE(deg) | Class | Mv | Err(arcsec) | d(arcsec)\n"
        " 331223 | 2011 BH68 | 03 59 53.42 | +19 57 19.3 | MB>Outer | 21.1 | 0.06 | 12.4\n"
    )
    hits = parse_skybot_text(sample)
    assert len(hits) == 1
    assert hits[0]["Name"] == "2011 BH68"


def test_difference_dipole_detector() -> None:
    rng = np.random.default_rng(42)
    clean = rng.normal(0.0, 5.0, size=(32, 32))
    yy, xx = np.mgrid[:32, :32]
    clean += 250.0 * np.exp(-((xx - 16) ** 2 + (yy - 16) ** 2) / (2 * 1.5**2))
    res_clean = analyze_difference_dipole(clean)
    assert res_clean["available"] is True
    assert res_clean["is_dipole"] is False

    dipole = rng.normal(0.0, 5.0, size=(32, 32))
    dipole += 250.0 * np.exp(-((xx - 15) ** 2 + (yy - 16) ** 2) / (2 * 1.2**2))
    dipole -= 230.0 * np.exp(-((xx - 17) ** 2 + (yy - 16) ** 2) / (2 * 1.2**2))
    res_dip = analyze_difference_dipole(dipole)
    assert res_dip["is_dipole"] is True
    assert res_dip["lobe_ratio"] >= 0.65


def _make_track_a_cand(
    oid: str,
    *,
    injected: bool = False,
    n_nights: int = 2,
    max_snr: float = 40.0,
    plx: float | None = None,
    e_plx: float | None = None,
    hist_gt3: int = 0,
    hist_gt5: int = 0,
    rebright: float | None = None,
    ra: float = 10.0,
    dec: float = -20.0,
) -> dict:
    dets = []
    for i in range(n_nights):
        dets.append(
            {
                "diaSourceId": f"900{i}",
                "mjd_tai": 61380.2 + i,
                "utc": "2026-12-08T04:48:00Z",
                "night_id": 61379 + i,
                "band": "g" if i == 0 else "r",
                "psfFlux": 10000.0,
                "psfFluxErr": 250.0,
                "snr": max_snr,
                "mag_ab": 21.4,
                "mag_err": 0.03,
                "reliability": 0.95,
                "is_dipole": False,
                "is_negative": False,
                "injected_flags": ["pixelFlags_injected"] if injected else [],
                "hard_pixel_flags": [],
                "is_clean": not injected,
            }
        )
    return {
        "candidate_id": f"A:{oid}",
        "track": "A",
        "primary_id": oid,
        "latest_dia_source_id": dets[-1]["diaSourceId"],
        "ss_designation": None,
        "ra": ra,
        "dec": dec,
        "first_mjd": dets[0]["mjd_tai"],
        "last_mjd": dets[-1]["mjd_tai"],
        "last_mag_ab": 21.4,
        "last_band": "r",
        "peak_mag_ab": 21.4,
        "max_snr": max_snr,
        "n_clean_detections": len(dets) if not injected else 0,
        "n_distinct_nights": n_nights if not injected else 0,
        "tags": ["hostless_candidate"],
        "bands": ["g", "r"],
        "photometry": {
            "detections": dets,
            "forced_photometry": [],
            "any_injected": injected,
            "n_clean_detections": len(dets) if not injected else 0,
            "n_distinct_nights": n_nights if not injected else 0,
            "max_snr": max_snr,
            "hist_gt3sig_count": hist_gt3,
            "hist_gt5sig_count": hist_gt5,
            "rebrightening_delta_mag": rebright,
        },
        "crossmatch": {
            "xm_gaiadr3_Plx": plx,
            "xm_gaiadr3_e_Plx": e_plx,
        },
        "cutout_metrics": {},
    }


def test_hostile_veto_gate_rules(tmp_path: Path) -> None:
    cfg = load_config()
    tns_db = tmp_path / "tns.db"
    tns_conn = init_tns_cache_db(tns_db)
    csv_body = (
        "2026-12-10 00:00:00 - 01:00:00\n"
        '"objid","name_prefix","name","ra","declination","redshift","type","discoverydate","reporting_group"\n'
        '"999","AT","2026test","20.0","-25.0","","","2026-12-09","LSST"\n'
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("tns_public_objects_01.csv", csv_body)
    load_tns_zip_into_db(tns_conn, buf.getvalue(), replace_all=True)
    tns_conn.close()

    # Disable Stage 2 network calls in unit test via monkeypatching or testing Stage 1 + fetch_visuals=False
    from src import veto_auditor

    orig_res = veto_auditor._check_fink_resolvers_stage2
    orig_sb = veto_auditor.query_skybot_x05
    veto_auditor._check_fink_resolvers_stage2 = lambda c, cfg, sess: []
    veto_auditor.query_skybot_x05 = lambda ra, dec, mjd, cfg, conn=None, session=None: []
    try:
        cands = [
            _make_track_a_cand("inj", injected=True),
            _make_track_a_cand("single_low", n_nights=1, max_snr=10.0),
            _make_track_a_cand("single_watch", n_nights=1, max_snr=35.0),
            _make_track_a_cand("gaia_star", plx=5.0, e_plx=0.5),
            _make_track_a_cand("tns_hit", ra=20.0, dec=-25.0),
            _make_track_a_cand("hist_var", hist_gt3=4, hist_gt5=3, rebright=0.4),
            _make_track_a_cand("hist_rebright", hist_gt3=4, hist_gt5=3, rebright=2.5),
            _make_track_a_cand("clean_new", n_nights=2, max_snr=40.0),
        ]
        res = audit_candidates(cands, cfg=cfg, tns_db_path=tns_db, fetch_visuals=False)
        by_id = {c["primary_id"]: c for c in res["candidates"]}

        assert by_id["inj"]["status"] == "VETOED"
        assert any(v["code"] == "RUBIN_INJECTED_FAKE" for v in by_id["inj"]["veto_reasons"])

        assert by_id["single_low"]["status"] == "VETOED"
        assert any(v["code"] == "SINGLE_NIGHT_UNCONFIRMED" for v in by_id["single_low"]["veto_reasons"])

        assert by_id["single_watch"]["status"] == "WATCHING"
        assert by_id["gaia_star"]["status"] == "VETOED"
        assert any(v["code"] == "GAIA_PARALLAX_STAR" for v in by_id["gaia_star"]["veto_reasons"])

        assert by_id["tns_hit"]["status"] == "VETOED"
        assert any(v["code"] == "ALREADY_IN_TNS" for v in by_id["tns_hit"]["veto_reasons"])

        assert by_id["hist_var"]["status"] == "VETOED"
        assert any(v["code"] == "HISTORICAL_VARIABILITY" for v in by_id["hist_var"]["veto_reasons"])

        assert by_id["hist_rebright"]["status"] == "WATCHING"
        assert by_id["clean_new"]["status"] == "NEW"
        assert by_id["clean_new"]["priority_score"] > by_id["single_watch"]["priority_score"]
    finally:
        veto_auditor._check_fink_resolvers_stage2 = orig_res
        veto_auditor.query_skybot_x05 = orig_sb


def test_delta_suppression_and_agent_circuit_breakers(tmp_path: Path) -> None:
    cfg = load_config()
    db_path = tmp_path / "watch.db"
    conn = init_db(db_path)

    # Seed 10 NEW surviving candidates -> prepare must cap at max_agent_candidates (8)
    for i in range(10):
        rec = _make_track_a_cand(f"cand_{i:02d}", max_snr=20.0 + i)
        rec["status"] = "NEW"
        rec["priority_bucket"] = "ORPHAN"
        rec["priority_score"] = 140.0 + i
        rec["veto_reasons"] = []
        rec["watch_reasons"] = []
        up = upsert_candidate(conn, rec, run_id="run_1")
        assert up["needs_agent_review"] is True
    conn.commit()

    bundles_dir = tmp_path / "bundles"
    manifest = prepare_agent_bundles(conn, cfg=cfg, run_id="run_1", bundles_root=bundles_dir)
    assert manifest["prepared_count"] == cfg["agent_circuit_breakers"]["max_agent_candidates"] == 8

    # Mark cand_00 reviewed, then upsert unchanged -> suppressed; then upsert |Δmag|=0.6 -> woken!
    from src.store import mark_candidate_reviewed

    mark_candidate_reviewed(conn, "A:cand_00", "run_1")
    rec0 = _make_track_a_cand("cand_00")
    rec0["status"] = "NEW"
    rec0["priority_bucket"] = "ORPHAN"
    rec0["priority_score"] = 140.0
    rec0["veto_reasons"] = []
    rec0["watch_reasons"] = []

    up_same = upsert_candidate(conn, rec0, run_id="run_2")
    assert up_same["needs_agent_review"] is False

    rec0["last_mag_ab"] = 20.8  # 0.6 mag brighter (>= 0.5)
    up_delta = upsert_candidate(conn, rec0, run_id="run_3")
    assert up_delta["needs_agent_review"] is True
    assert any("MAG_DELTA" in r for r in up_delta["delta_reasons"])

    # Contradiction detection: KEEP on WATCHING/single-night or dipole
    contradictions = detect_contradictions(
        {
            "candidate_id": "A:watch",
            "verdict": "KEEP",
            "confidence": 0.9,
            "kill_reasons": [],
            "physical_hypothesis": "Bright 17.5 mag transient",
            "evidence_checks": {"cutout_clean": True},
        },
        {
            "candidate_id": "A:watch",
            "track": "A",
            "status": "WATCHING",
            "n_distinct_nights": 1,
            "last_mag_ab": 21.4,
            "peak_mag_ab": 21.4,
            "cutout_metrics": {"dipole": {"is_dipole": True}},
        },
    )
    assert len(contradictions) >= 3
    conn.close()


def test_fink_sentinel_strings_and_persistent_variable(tmp_path: Path) -> None:
    cfg = load_config()
    tns_db = tmp_path / "empty_tns.db"
    conn = init_tns_cache_db(tns_db)
    conn.close()

    from src import veto_auditor

    orig_res = veto_auditor._check_fink_resolvers_stage2
    orig_sb = veto_auditor.query_skybot_x05
    veto_auditor._check_fink_resolvers_stage2 = lambda c, cfg, sess: []
    veto_auditor.query_skybot_x05 = lambda ra, dec, mjd, cfg, conn=None, session=None: []
    try:
        clean_with_sentinels = _make_track_a_cand("sentinel_ok", n_nights=2, max_snr=45.0)
        clean_with_sentinels["crossmatch"] = {
            "xm_tns_fullname": "nan",
            "xm_gaiadr3_DR3Name": "Fail",
            "xm_vsx_Type": "nan",
            "xm_gcvs_type": "None",
            "xm_milliquas_type": "nan",
            "xm_simbad_otype": "Fail",
            "xm_spicy_class": float("nan"),
        }

        persistent_var = _make_track_a_cand("persistent_agn", n_nights=20, max_snr=90.0)
        persistent_var["first_mjd"] = 61250.0
        persistent_var["last_mjd"] = 61380.0

        res = audit_candidates([clean_with_sentinels, persistent_var], cfg=cfg, tns_db_path=tns_db, fetch_visuals=False)
        by_id = {c["primary_id"]: c for c in res["candidates"]}
        assert by_id["sentinel_ok"]["status"] == "NEW"
        assert by_id["persistent_agn"]["status"] == "VETOED"
        assert any(v["code"] == "PERSISTENT_VARIABLE_OR_AGN" for v in by_id["persistent_agn"]["veto_reasons"])
    finally:
        veto_auditor._check_fink_resolvers_stage2 = orig_res
        veto_auditor.query_skybot_x05 = orig_sb


def test_track_b_same_band_outburst_and_fits_pc_wcs() -> None:
    flags = discover_bad_pixel_flags(schemas_dir=Path("nonexistent_dir"))
    # Different bands (u=22.1, i=20.2) without ephVmag must NOT produce a false outburst
    color_only_rows = [
        {"r:diaSourceId": "1", "r:midpointMjdTai": 61383.1, "r:band": "u", "r:psfFlux": 5000.0, "r:psfFluxErr": 100.0, "r:snr": 50.0},
        {"r:diaSourceId": "2", "r:midpointMjdTai": 61383.2, "r:band": "i", "r:psfFlux": 30000.0, "r:psfFluxErr": 100.0, "r:snr": 300.0},
    ]
    phot_color = _summarize_track_b_sso(color_only_rows, flags, ssoft_info=None)
    assert phot_color["outburst_jump_mag"] is None

    # Same band brightening (i=19.4 -> i=17.1) MUST detect an outburst jump <= -0.75
    outburst_rows = [
        {"r:diaSourceId": "1", "r:midpointMjdTai": 61380.1, "r:band": "i", "r:psfFlux": 63000.0, "r:psfFluxErr": 200.0, "r:snr": 300.0},
        {"r:diaSourceId": "2", "r:midpointMjdTai": 61381.1, "r:band": "i", "r:psfFlux": 63000.0, "r:psfFluxErr": 200.0, "r:snr": 300.0},
        {"r:diaSourceId": "3", "r:midpointMjdTai": 61383.1, "r:band": "i", "r:psfFlux": 525000.0, "r:psfFluxErr": 500.0, "r:snr": 1000.0},
    ]
    phot_out = _summarize_track_b_sso(outburst_rows, flags, ssoft_info=None)
    assert phot_out["outburst_jump_mag"] is not None and phot_out["outburst_jump_mag"] <= -2.0

    # FITS header with PC1_1..PC2_2 and NO CTYPE1/CTYPE2 must still parse wcs_ok=True
    hdu = fits.PrimaryHDU(data=np.zeros((32, 32), dtype=np.float32))
    hdu.header["PC1_1"] = -4.8e-5
    hdu.header["PC1_2"] = 2.7e-5
    hdu.header["PC2_1"] = 2.7e-5
    hdu.header["PC2_2"] = 4.8e-5
    hdu.header["CDELT1"] = 1.0
    hdu.header["CDELT2"] = 1.0
    buf = io.BytesIO()
    hdu.writeto(buf)
    wcs_info = _wcs_orientation_from_fits(buf.getvalue())
    assert wcs_info["wcs_ok"] is True
    assert abs(wcs_info["pixel_scale_arcsec"] - 0.198) < 0.02


def test_fink_resolver_tns_without_fullname_is_not_vetoed() -> None:
    from src.veto_auditor import _check_fink_resolvers_stage2

    class _FakeResp:
        def __init__(self, payload):
            self.status_code = 200
            self._payload = payload

        def json(self):
            return self._payload

    class _FakeSess:
        def post(self, url, json=None, timeout=None):
            if json["resolver"] == "tns":
                # Fink returns diaObjectId-only dict when NOT in TNS
                return _FakeResp([{"r:diaObjectId": json["name_or_id"]}])
            return _FakeResp([{"r:diaObjectId": json["name_or_id"], "f:main_label_crossmatch": "Fail"}])

    cfg = load_config()
    cand = {"primary_id": "170068069992890391", "crossmatch": {}}
    assert _check_fink_resolvers_stage2(cand, cfg, _FakeSess()) == []


def test_stage2_parallel_visual_cap_and_track_b_desi_skip(tmp_path: Path) -> None:
    from src import veto_auditor
    from src.ingest_fink import enrich_visuals_with_wcs_and_desi

    # 1. Verify fetch_desi=False skips DESI DR10 HTTP GET completely
    called_urls: list[str] = []

    class _FakeResp:
        def __init__(self, status=404, content=b""):
            self.status_code = status
            self.content = content

    class _FakeSess:
        def post(self, url, json=None, timeout=None):
            return _FakeResp(404, b"")

        def get(self, url, timeout=None):
            called_urls.append(url)
            return _FakeResp(200, b"")

    cfg = load_config()
    vis_b = enrich_visuals_with_wcs_and_desi(
        {"latest_dia_source_id": "123", "ra": 10.0, "dec": -20.0},
        {},
        cfg=cfg,
        session=_FakeSess(),
        fetch_desi=False,
    )
    assert vis_b["desi_skipped_track_b"] is True
    assert vis_b["dr10_available"] is False
    assert called_urls == []

    # 2. Verify max_visual_enrich_track_a caps Stage 2B calls while Stage 2A runs on all & returns timings
    cfg["api"]["stage2_workers"] = 4
    cfg["veto"]["max_stage2_track_a"] = 5
    cfg["veto"]["max_visual_enrich_track_a"] = 2

    tns_db = tmp_path / "empty_tns.db"
    tconn = init_tns_cache_db(tns_db)
    tconn.close()
    wconn = init_db(tmp_path / "watch.db")

    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[:32, :32]
    clean_diff = rng.normal(0.0, 5.0, size=(32, 32))
    clean_diff += 300.0 * np.exp(-((xx - 16) ** 2 + (yy - 16) ** 2) / (2 * 1.5**2))

    stage2a_calls: list[str] = []
    stage2b_calls: list[str] = []

    orig_res = veto_auditor._check_fink_resolvers_stage2
    orig_sb_uncached = veto_auditor._fetch_skybot_uncached
    orig_arr = veto_auditor.fetch_cutout_arrays
    orig_enrich = veto_auditor.enrich_visuals_with_wcs_and_desi

    veto_auditor._check_fink_resolvers_stage2 = lambda c, cfg, sess: []
    veto_auditor._fetch_skybot_uncached = lambda ra, dec, mjd, cfg, sess: (
        f"{mjd:.4f}_{ra:.4f}_{dec:.4f}_30.0",
        mjd + 2400000.5,
        ra,
        dec,
        30.0,
        "",
        [],
    )

    def _fake_arr(cand, cfg=None, session=None):
        stage2a_calls.append(cand["candidate_id"])
        return {"science": clean_diff, "template": clean_diff, "difference": clean_diff}

    def _fake_enrich(cand, arrays, cfg=None, session=None, fetch_desi=True):
        stage2b_calls.append(cand["candidate_id"])
        return {
            "cutout_arrays": arrays,
            "wcs_info": {"wcs_ok": True, "pixel_scale_arcsec": 0.2},
            "desi_image": None,
            "dr10_available": False,
            "desi_skipped_track_b": not fetch_desi,
        }

    veto_auditor.fetch_cutout_arrays = _fake_arr
    veto_auditor.enrich_visuals_with_wcs_and_desi = _fake_enrich
    try:
        cands = [_make_track_a_cand(f"p{i}", n_nights=2, max_snr=30.0 + i, ra=10.0 + i) for i in range(4)]
        res = audit_candidates(cands, cfg=cfg, conn=wconn, tns_db_path=tns_db, fetch_visuals=True)
        assert len(stage2a_calls) == 4
        assert len(stage2b_calls) == 2
        assert set(res["timings"].keys()) == {"stage1_s", "stage2a_s", "stage2b_s"}
        assert wconn.execute("SELECT COUNT(*) FROM skybot_cache").fetchone()[0] == 4
    finally:
        veto_auditor._check_fink_resolvers_stage2 = orig_res
        veto_auditor._fetch_skybot_uncached = orig_sb_uncached
        veto_auditor.fetch_cutout_arrays = orig_arr
        veto_auditor.enrich_visuals_with_wcs_and_desi = orig_enrich
        wconn.close()


def test_tns_draft_keep_filter_and_simbad_tap_fallback() -> None:
    from src.build_digest import _build_tns_draft_rows
    from src.veto_auditor import query_simbad_tap

    c_keep = _make_track_a_cand("111", n_nights=3)
    c_keep["status"] = "NEW"
    c_watch = _make_track_a_cand("222", n_nights=3)
    c_watch["status"] = "NEW"
    c_unrev = _make_track_a_cand("333", n_nights=3)
    c_unrev["status"] = "NEW"

    # Without reviews: all 3 included with LSST-AP-DO-<id>
    drafts_no_rev, held0, filtered0 = _build_tns_draft_rows([c_keep, c_watch, c_unrev], reviews_map={})
    assert filtered0 is False
    assert held0 == 0
    assert [d["internal_name"] for d in drafts_no_rev] == [
        "LSST-AP-DO-111",
        "LSST-AP-DO-222",
        "LSST-AP-DO-333",
    ]

    # With reviews: strictly KEEP only
    revs = {
        "A:111": [{"reviewer_role": "orchestrator", "verdict": "KEEP"}],
        "A:222": [{"reviewer_role": "orchestrator", "verdict": "WATCH"}],
    }
    drafts_rev, held1, filtered1 = _build_tns_draft_rows([c_keep, c_watch, c_unrev], reviews_map=revs)
    assert filtered1 is True
    assert held1 == 2
    assert [d["internal_name"] for d in drafts_rev] == ["LSST-AP-DO-111"]

    # SIMBAD TAP fallback: CfA Harvard fails -> IDIA South Africa succeeds
    called: list[str] = []

    class _TapResp:
        def __init__(self, code, data):
            self.status_code = code
            self._data = data

        def json(self):
            return {"data": self._data}

    class _TapSess:
        def get(self, url, params=None, timeout=None):
            called.append(url)
            if "cfa.harvard.edu" in url:
                return _TapResp(503, [])
            return _TapResp(200, [["HD 12345", "Star", 10.0, -20.0, 0.8]])

    cfg = load_config()
    hits = query_simbad_tap(10.0, -20.0, cfg, _TapSess())
    assert len(called) == 2
    assert "cfa.harvard.edu" in called[0] and "simbad.idia.ac.za" in called[1]
    assert hits == [{"main_id": "HD 12345", "otype": "Star", "ra": 10.0, "dec": -20.0, "sep_arcsec": 0.8}]


def test_sync_tns_degrades_gracefully_on_http_403(tmp_path: Path):
    import requests
    from src.sync_tns import sync_tns_catalog

    class _Resp403:
        status_code = 403
        headers: dict[str, str] = {}
        content = b""

        def raise_for_status(self):
            raise requests.HTTPError("403 Client Error: Forbidden")

    class _Sess403:
        def head(self, url, headers=None, timeout=None):
            return _Resp403()

        def get(self, url, headers=None, timeout=None):
            return _Resp403()

    res = sync_tns_catalog(
        cfg=load_config(),
        tns_db_path=tmp_path / "tns_cache.db",
        watch_db_path=tmp_path / "rubin_watch.db",
        session=_Sess403(),
    )
    assert res["degraded"] is True
    assert res["total_rows"] == 0
    assert "403" in str(res["error"])





