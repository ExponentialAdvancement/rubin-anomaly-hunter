# Manual TNS Verification Dossier: `KEEP` Candidates (2026-12-10)

> **Guardrail:** Manual human inspection only — **no automated TNS submission** exists in this pipeline. All figures below come directly from `data/rubin_watch.db`, `data/tns_cache.db`, and live archive queries executed on 2026-12-10/11 UTC.

---

## 1. Rank #1 — `A:171264337719590923` (`ORPHAN`, Score `173.24`)

- **Coordinates:** `RA = 58.828667 deg`, `Dec = -48.306861 deg` (`03:55:18.88 -48:18:24.70` ICRS)
- **Discovery & Evolution:**
  - `12` clean detections across `6` distinct Chilean nights from `MJD 61371.2658` (`2026-11-27T06:22:05Z`) to `MJD 61383.3233` (`2026-12-09T07:44:53Z`) in `g, r, i, z`.
  - `peak_mag_ab = 22.2623` (`g`), `last_mag_ab = 22.7318 ± 0.0802` (`i`, `psfFlux = 2932.66 ± 216.61 nJy`), `max_snr = 33.0`, `mag_rate_per_day = +0.033`.
  - **Cooling signature:** `g` fades ~`1.01 mag` (`22.2623 → 23.2701`) faster than `i` (`22.3014 → 22.7318`) over 12.1 days; `clf_cats_class = 11` (`0.9987`), `clf_snnSnVsOthers_score = 0.8402`.
  - **Cutout & Host:** Clean positive Difference PSF (`pos_peak = 150.9`, `neg_peak_abs = 72.86`, `lobe_ratio = 0.483`, `is_dipole = false`). Blank sky at crosshair in DESI DR10; faint irregular host structure visible near crosshair in Rubin Template.
- **External Archive Clearance:**
  - **TNS (`30"` local catalog, `215,343` objects):** `0` matches.
  - **SIMBAD CfA Harvard TAP (`15"`):** `0` sources (`[]`, HTTP 200).
  - **Fink Broker Crossmatches & SkyBoT (`-loc=X05`, `30"`):** Clear (Gaia DR3, VSX, GCVS, Milliquas, SPICY, Fink TNS/SIMBAD resolvers, SkyBoT all clear).
  - **NED (`15"`):** `2` offset galaxies only — `WISEA J035518.21-481821.9` (`IrS`, `~7.2"` NW) and `WISEA J035518.79-481834.3` (`G`, `~9.7"` S, `19.83 mag`). **No NED object within `7.2"`.**
  - **Endpoints unavailable during check:** Fink LSST `/conesearch` (read timeout), NOIRLab `ls_dr10.tractor` (read timeout), Fink ZTF (HTTP 500; Dec `-48.3` is outside ZTF footprint).
- **Pre-Discovery Non-Detection Status:**
  - Fink `/api/v1/fp` returned `9` forced-photometry epochs spanning `MJD 61373.1530` to `61383.3233` (`0` rows prior to `MJD 61371.2658`).
  - **Manual TNS Reporting Path:** Use TNS's accepted **`Archival info: Other`** option documenting the **DESI DR10 + Rubin Template non-detection** (blank sky at crosshair in both deep archival images; check Rubin/Fink portal history for any earlier visit date if desired).
- **Human Inspection Links:**
  - Fink LSST: https://lsst.fink-portal.org/171264337719590923
  - DESI Legacy Viewer: https://www.legacysurvey.org/viewer?ra=58.828667&dec=-48.306861&layer=ls-dr10&zoom=15
  - TNS Search (`10"`): https://www.wis-tns.org/search?ra=58.82867&decl=-48.30686&radius=10&coords_unit=arcsec
  - SIMBAD (CfA): https://simbad.cfa.harvard.edu/simbad/sim-coo?Coord=58.828667+-48.306861&Radius=15&Radius.unit=arcsec
  - Aladin Lite: https://aladin.cds.unistra.fr/AladinLite/?target=58.828667%20-48.306861&fov=0.05

---

## 2. Rank #2 — `A:171194031202107458` (`ORPHAN`, Score `168.55`, COSMOS DDF)

- **Coordinates:** `RA = 149.390588 deg`, `Dec = +2.648957 deg` (`09:57:33.74 +02:38:56.24` ICRS)
- **Discovery & Evolution:**
  - `102` clean detections (`107` total) across `5` distinct Chilean nights from `MJD 61355.3357` (`2026-11-11T08:02:47Z`) to `MJD 61383.3259` (`2026-12-09T07:48:36Z`) in `g, r, i, z`.
  - `peak_mag_ab = 22.2335` (`i`), `last_mag_ab = 23.2320 ± 0.1033` (`i`, `psfFlux = 1850.06 ± 176.08 nJy`), `max_snr = 14.22`, `mag_rate_per_day = +0.038`.
  - **Cooling signature:** `g` drops from `~22.9` (`MJD 61355–61357`) to forced-photometry non-detection (`> 24.55 mag` 5σ limit at `MJD 61382.3`) while `r/i/z` remain `~22.5–23.6 mag`; `clf_cats_class = 11` (`0.99998`), `clf_snnSnVsOthers_score = 0.8493`.
  - **Cutout & Host:** Clean positive Difference PSF (`pos_peak = 130.4`, `neg_peak_abs = 58.84`, `lobe_ratio = 0.451`, `is_dipole = false`) offset `~0.2–0.3"` NW of a faint Rubin Template host (blank at crosshair in DESI DR10).
- **External Archive Clearance:**
  - **TNS (`30"` local catalog, `215,343` objects):** `0` matches.
  - **SIMBAD CfA Harvard TAP (`15"`):** `3` offset COSMOS galaxies only (`COSMOS2015 889218` at `4.29"`, `COSMOS2015 886784` at `11.64"`, `COSMOS2015 889605` at `12.25"` — `0` stars/QSO/AGN within `15"`, HTTP 200).
  - **ALeRCE ZTF (`10"`):** `0` ZTF alerts (`[]`, HTTP 200).
  - **Pan-STARRS DR2 (`5"`):** `0` cataloged sources (`[]`, HTTP 200).
  - **Fink Broker Crossmatches & SkyBoT (`-loc=X05`, `30"`):** Clear (Gaia DR3, VSX, GCVS, Milliquas, SPICY, Fink TNS/SIMBAD resolvers, SkyBoT all clear).
  - **Endpoints unavailable during check:** Fink LSST `/conesearch`, VizieR COSMOS2020 TAP, NOIRLab `ls_dr10.tractor` (read timeouts); NED (HTTP 503).
- **Pre-Discovery Non-Detection Status:**
  - Fink `/api/v1/fp` returned `135` forced-photometry epochs spanning `MJD 61380.2765` to `61383.3259` (`0` rows prior to `MJD 61355.3357`).
  - **Manual TNS Reporting Path:** Use TNS's accepted **`Archival info: Other`** option documenting the **DESI DR10 + Rubin Template non-detection** (supported by Pan-STARRS DR2 `0` sources within `5"` and ALeRCE ZTF `0` alerts within `10"`).
- **Human Inspection Links:**
  - Fink LSST: https://lsst.fink-portal.org/171194031202107458
  - DESI Legacy Viewer: https://www.legacysurvey.org/viewer?ra=149.390588&dec=2.648957&layer=ls-dr10&zoom=15
  - TNS Search (`10"`): https://www.wis-tns.org/search?ra=149.39059&decl=2.64896&radius=10&coords_unit=arcsec
  - SIMBAD (CfA): https://simbad.cfa.harvard.edu/simbad/sim-coo?Coord=149.390588+%2B2.648957&Radius=15&Radius.unit=arcsec
  - Aladin Lite: https://aladin.cds.unistra.fr/AladinLite/?target=149.390588%202.648957&fov=0.05
