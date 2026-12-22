#!/usr/bin/env python3
"""One-off smoke test for COSMIC-2 as a second RO data source (plan:
"Adding COSMIC-2 as a second RO data source", 2026-12).

Demonstrates cfg.ro_mission_sources="both" pulling from two separately
-foldered RO sources -- PlanetiQ ("piq") and COSMIC-2 -- and merging them
through the real, unmodified observation_stream.assemble(cfg) path (no
CycleConfig/run_package changes needed to use it). Uses the two real
example podTc2 files under Data/Tomography_data/ rather than synthetic
ones, each copied into its own one-file staging directory so
ro_kwargs/cosmic2_kwargs can each point at a clean, single-mission folder
(the way a real piq-folder/cosmic2-folder archive split would look).

Honest result to expect: the piq file produces one accepted observation
entry, as it always has. The one COSMIC-2 example file available is a
short, high-altitude arc whose tangent point coincides with the LEO
receiver itself for every sample -- a real geometry edge case that the
existing, unmodified per-file QC (mirrored unchanged from the piq parser)
correctly rejects, not a bug in the new mission wiring. This script
prints that outcome explicitly rather than hiding it; see
observation_preparation/test_ro_cosmic2_source.py for tests that exercise
the full accept path against a synthetic (but geometrically genuine)
descending occultation.
"""
import shutil
import sys
from pathlib import Path

import netCDF4

REPO = Path("/Users/cwang/Documents/Consulting/PlanetIQ/Code/IonosphereTomography")
for p in (REPO, REPO / "Parameterization", REPO / "EDPSamples", REPO / "IRI_Sample_Inputs", REPO / "Spline_Basis"):
    sys.path.insert(0, str(p))

from Assimilation_Cycle import CycleConfig
from Assimilation_Cycle import observation_stream

DATA_DIR = Path("/Users/cwang/Documents/Consulting/PlanetIQ/Data/Tomography_data")
PIQ_FILE = DATA_DIR / "podTc2_GN04.2025.237.20.31.0018.G25.01_0000.0001_nc"
COSMIC2_FILE = DATA_DIR / "podTc2_C2E4.2025.237.20.31.0020.G26.01_0001.0001_nc"

OUT = Path("/Users/cwang/Documents/Consulting/PlanetIQ/Runs/Tomography_Test/Claude_Test/cosmic2_ro_smoke_test")
PIQ_DIR = OUT / "piq_folder"
COSMIC2_DIR = OUT / "cosmic2_folder"

for d in (PIQ_DIR, COSMIC2_DIR):
    d.mkdir(parents=True, exist_ok=True)
shutil.copy(PIQ_FILE, PIQ_DIR / PIQ_FILE.name)
shutil.copy(COSMIC2_FILE, COSMIC2_DIR / COSMIC2_FILE.name)

with netCDF4.Dataset(PIQ_FILE) as nc:
    center_lat, center_lon = float(nc.lat_tecmax_tangent), float(nc.lon_tecmax_tangent)

cfg = CycleConfig(
    start_time="2025-08-25T00:00:00",
    end_time="2025-08-26T00:00:00",
    center_lat=center_lat, center_lon=center_lon, radius_km=5000.0,
    obs_sources="RO",
    ro_mission_sources="both",
    ro_kwargs=dict(
        podtc_dir=str(PIQ_DIR), roi_mode="tangent_point",
        min_valid_rays=1, max_lowest_tangent_alt_km=None,
        require_dcb_flags=False, include_abel=False,
    ),
    cosmic2_kwargs=dict(
        podtc_dir=str(COSMIC2_DIR), roi_mode="tangent_point",
        min_valid_rays=1, max_lowest_tangent_alt_km=None,
        require_dcb_flags=False, include_abel=False,
    ),
)

entries = observation_stream._load_or_compute_ro(cfg)
print(f"Merged entries from both RO missions: {len(entries)}")
for e in entries:
    print(f"  obs_source={e.obs_source!r}  n_rays={e.n_rays}  label={e.label!r}")

n_piq = sum(1 for e in entries if e.obs_source == "RO_podTc2")
n_cosmic2 = sum(1 for e in entries if e.obs_source == "RO_podTc2_cosmic2")
print(f"piq entries: {n_piq} (expected 1)")
print(f"cosmic2 entries: {n_cosmic2} (expected 0 -- this file's tangent point "
      "coincides with the LEO itself for every sample; see module docstring)")
