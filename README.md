# rubin-anomaly-hunter

Automated daily **Vera C. Rubin Observatory (LSST)** transient and Solar System anomaly discovery pipeline powered by **Fink's public LSST REST API** (`https://api.lsst.fink-portal.org/api/v1/`).

## Architecture

1. **Deterministic Python Backbone (`uv`, zero LLM calls):**
   - `src/schema_sync.py`: Dynamically fetches `/api/v1/tags`, `/api/v1/blocks`, `/api/v1/explore`, `/api/v1/ssoft`, and `/api/v1/schema` for all endpoints, validates requested columns, and discovers Rubin pixel/streak/injected flags.
   - `src/sync_tns.py`: Downloads the zero-key public TNS CSV + hourly deltas into a separate `.gitignore`d SQLite cache (`data/tns_cache.db`) for millisecond `3"` cone matching.
   - `src/ingest_fink.py`:
     - **Track A (Extragalactic & Unknowns):** Polls API-supported extragalactic/hostless/fast/SN Fink tags, deduplicates within `3"`, and batches `/api/v1/objects`, `/api/v1/sources`, and `/api/v1/fp` (forced photometry) to extract last non-detection 3σ/5σ limits and pre-discovery baselines.
     - **Track B (Solar System Anomalies):** Queries `/api/v1/explore` (`SSO/MPC`), `/api/v1/ssoft` phase-curve outliers, `ssodnet` reverse resolver, and `/api/v1/sso` to detect cometary outbursts, phase-curve residuals, and non-trailed extendedness.
     - Fetches `32x32` cutouts (`/api/v1/cutouts`), FITS WCS orientation (North-up / East-left), and DESI Legacy Surveys DR10 host cutouts.
   - `src/veto_auditor.py`: Non-negotiable hostile veto gate logging every rejection in `data/rubin_watch.db` (`veto_log`): injected fakes, bad pixels, dipoles, single-night alerts, TNS matches, Gaia DR3/VSX/GCVS/SIMBAD/Milliquas/SPICY contaminants, IMCCE SkyBoT (`-loc=X05`) moving objects, and pre-discovery forced-photometry persistence.
   - `src/store.py`: Single source of truth (`data/rubin_watch.db`) with delta-only agent wakeup suppression.
   - `src/build_digest.py`: Generates Matplotlib PNGs and a standalone dark-mode HTML dashboard (`reports/YYYY-MM-DD_digest.html`, `reports/latest_digest.html`, `reports/index.html`) strictly from `data/rubin_watch.db`, including a **manual-only** pre-filled TNS draft table (never automated TNS submission).

2. **Manual-Only Adversarial Agent Triage (`src/agent_triage.py`):**
   - Scheduled runs strictly enforce `--deterministic-only` (zero LLM calls).
   - When you explicitly want an adversarial morning audit of surviving finalists (capped at `max_agent_candidates: 8`, `llm_max_retries: 0`):
     ```bash
     uv run python src/agent_triage.py prepare
     # Dispatch 1 Hydrogen High skeptic subagent per bundle in data/agent_bundles/<run_id>/
     uv run python src/agent_triage.py ingest --input path/to/verdicts --role skeptic_subagent --model "Hydrogen High"
     uv run python src/agent_triage.py orchestrator-packet
     # Rebuild digest to display agent verdicts & deterministic contradiction flags:
     uv run python src/build_digest.py
     ```

## Quick Start

```bash
uv sync
uv run python src/run_nightly.py --deterministic-only --hours 48
uv run pytest -v
```

## GitHub Actions & Pages

`.github/workflows/nightly_rubin_watch.yml` runs daily at `10:30 UTC` (`04:30 AM CST`), caches heavy TNS/SSoFT caches (`data/tns_cache.db`, `data/ssoft_cache.csv`) via `actions/cache`, commits lightweight state (`data/rubin_watch.db`, `data/schemas/`, `reports/`) back to the repo, and deploys `reports/` (`index.html`) to GitHub Pages.

To enable GitHub Pages: in your GitHub repository go to **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Citation

If you use this software, please cite it via the **"Cite this repository"** button on GitHub (metadata in [`CITATION.cff`](CITATION.cff)) or the Zenodo DOI for the release you used.

Data acknowledgement: alerts originate from the Vera C. Rubin Observatory Legacy Survey of Space and Time (LSST) and are distributed by the [Fink](https://fink-broker.org/) alert broker.

## License

Released under the [MIT License](LICENSE).
