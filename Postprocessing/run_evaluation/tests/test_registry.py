"""Milestone M1: inventory, label suggestions, effective configuration, registry check, coworkers' workbook."""
from __future__ import annotations

import json

import pandas as pd
import pytest

from Postprocessing.run_evaluation import engine
from Postprocessing.run_evaluation.config import registry as R
from Postprocessing.run_evaluation.inventory import label_suggestions, scan, spline_transform

from conftest import ROI, make_hour

QUIET = dict(log=lambda *a, **k: None)


@pytest.mark.parametrize("label, expected", [
    ("MIL_aug2529_2025_ROI3000kmRadius_Op3Boost_PowerLaw1p1Spline_200kmHorizontalBoostScale_10TECUObsErr",
     dict(site="MIL", roi_radius_km=3000.0, boost_amplitude=0.3, spline_transform="pow1p1",
          boost_horizontal_scale_km=200.0, obs_sigma_tecu=10.0)),
    ("MIL_aug2530_2025_R2k_BOp3_Obs5_IRIScale1_LOSfrac0p65_PCAdisScale100_3Dp_1Dp",
     dict(site="MIL", roi_radius_km=2000.0, boost_amplitude=0.3, obs_sigma_tecu=5.0, iri_sampling_scale=1.0,
          ro_los_fraction_required=0.65, pca_retention_scale=100.0)),
    ("MIL_aug27_2025_R2k_BOp3_Obs5_IRIScale1_LOSfracOp65_PCAdisScale1_3D_1D",
     dict(ro_los_fraction_required=0.65, pca_retention_scale=1.0)),
    ("MIL_aug2727_2025_ROI2000kmRadius_Op3Boost_AreaInclusion100", dict(ro_los_fraction_required=1.0)),
    ("MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_Log10Spline", dict(spline_transform="log10")),
    ("MIL_aug2529_2025_ROI4000kmRadius_Op3Boost_PowerLaw2Spline_500kmHorizontalBoostScale",
     dict(spline_transform="pow2", boost_horizontal_scale_km=500.0, roi_radius_km=4000.0)),
    ("may2025_ROI3000kmRadius_0p3Boost", dict(roi_radius_km=3000.0, boost_amplitude=0.3)),
])
def test_label_suggestions(label, expected):
    got = label_suggestions(label)
    for k, v in expected.items():
        assert got.get(k) == v, (k, got)


def test_site_from_prefix():
    from Postprocessing.run_evaluation.inventory import site_from_prefix
    assert site_from_prefix("tromso_allstyles_boosted_20250518_2100_2200") == "TRO"
    assert site_from_prefix("mil_allstyles_no_boost_20250827_1400_1500") == "MIL"
    assert site_from_prefix("other_x") is None and site_from_prefix(None) is None


def test_spline_transform_names():
    assert spline_transform("pow", 2.0) == "pow2" and spline_transform("pow", 1.1) == "pow1p1"
    assert spline_transform("log10", None) == "log10" and spline_transform("linear", 1.0) == "linear"


def test_effective_config_boost_only_for_boosted():
    reg = {"RUN": dict(roi_radius_km=2000.0, boost_amplitude=0.3, boost_horizontal_scale_km=200.0, styles=["SPLINE"],
                       hours=["h1"])}
    df = R.effective_config(reg).set_index("condition")
    assert df.loc["boosted", "boost_amplitude"] == 0.3 and df.loc["boosted", "boost_horizontal_scale_km"] == 200.0
    assert pd.isna(df.loc["no_boost", "boost_amplitude"]) and pd.isna(df.loc["no_boost", "boost_horizontal_scale_km"])
    assert df.loc["no_boost", "roi_radius_km"] == 2000.0 and "hours" not in df.columns


def _tree(tmp_path):
    root = tmp_path / "archive"
    for hour in ("2025-08-27_14001500", "2025-08-27_15001600", "2025-08-27_16001700"):
        make_hour(root / "MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline", hour)
        make_hour(root / "MIL_aug2529_2025_ROI3000kmRadius_Op3Boost_PowerLaw1p1Spline_200kmHorizontalBoostScale",
                  hour, roi=dict(ROI, roi_radius_km=3000.0), alpha=1.1)
    return root


def test_inventory_scan_reads_recorded_configuration(tmp_path):
    shallow = scan([_tree(tmp_path)], **QUIET).set_index("run_label")
    m0 = json.loads(shallow.iloc[0]["metadata"])
    assert "roi_radius_km" in m0 and "n_ensemble" not in m0 and "spline_transform" not in m0
    inv = scan([_tree(tmp_path)], deep=True, **QUIET).set_index("run_label")
    r = inv.loc["MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline"]
    assert r["n_hours"] == 3 and json.loads(r["styles"]) == ["SPLINE"]
    assert json.loads(r["conditions"]) == ["boosted", "no_boost"]
    meta = json.loads(r["metadata"])
    assert meta["roi_radius_km"] == 2000.0 and meta["ro_los_fraction_required"] == 0.65
    assert meta["boost_amplitude"] == 0.3 and meta["boost_log_space"] is True
    assert meta["n_ensemble"] == 2000 and meta["iri_sampling_scale"] == 1.0 and meta["spline_transform"] == "pow2"
    assert json.loads(inv.iloc[1]["metadata"])["spline_transform"] == "pow1p1"


def test_check_finds_the_issues(tmp_path):
    inv = scan([_tree(tmp_path)], deep=True, **QUIET)
    reg = {
        "MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline": dict(
            site="MIL", roi_radius_km=3000.0,                      # wrong: files say 2000
            obs_sigma_tecu=None,                                    # missing
            ro_los_fraction_required=0.65, iri_sampling_scale=1.0, boost_amplitude=0.3,
            boost_horizontal_scale_km=500.0, styles=["SPLINE"], spline_transform="pow2",
            hours=["2025-08-27_14001500", "2025-08-27_15001600"],  # one hour not listed
            colour="blue"),                                         # unknown key
        "MIL_registered_but_absent": dict(roi_radius_km=2000.0),
    }
    stations = [dict(code="MIL", type="isr", id="MIL_ISR", lat=42.6195, lon=-71.4917)]
    issues = R.check(reg, inv, stations)
    got = set(zip(issues["run_label"].str[:40], issues["issue"], issues["key"]))
    pw2 = "MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline"[:40]
    assert (pw2, "disagrees with run files", "roi_radius_km") in got
    assert (pw2, "missing value", "obs_sigma_tecu") in got
    assert (pw2, "hours differ", "hours") in got
    assert (pw2, "unknown key", "colour") in got
    assert ("MIL_registered_but_absent", "not in inventory", "") in got
    assert any(i == "unregistered" for _, i, _ in got)
    assert not any(k == "site" for _, i, k in got if i == "disagrees with run files")   # centre matches MIL


def test_workbook_round_trip(tmp_path):
    inv = scan([_tree(tmp_path)], deep=True, **QUIET)
    reg = {"MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline": dict(roi_radius_km=2000.0, obs_sigma_tecu=5.0)}
    stations = [dict(code="MIL", type="isr", id="MIL_ISR", lat=42.6195, lon=-71.4917)]
    issues = R.check(reg, inv, stations)
    path = tmp_path / "check.xlsx"
    R.write_sheet(path, reg, inv, issues, stations)
    import openpyxl
    wb = openpyxl.load_workbook(path)
    assert wb.sheetnames == ["Instructions", "Registry", "Issues", "Field guide"]
    yellow = [c for row in wb["Registry"].iter_rows() for c in row if c.fill.fgColor.rgb == "00FFF2B2"]
    assert yellow                                                   # suggestions are marked
    back = R.read_sheet(path)
    new = back["MIL_aug2529_2025_ROI3000kmRadius_Op3Boost_PowerLaw1p1Spline_200kmHorizontalBoostScale"]
    assert new["roi_radius_km"] == 3000.0 and new["boost_horizontal_scale_km"] == 200.0
    assert new["spline_transform"] == "pow1p1" and new["styles"] == ["SPLINE"] and len(new["hours"]) == 3
    assert new["site"] == "MIL" and new["boost_log_space"] is True and "obs_sigma_tecu" not in new
    old = back["MIL_aug2529_2025_ROI2000kmRadius_Op3Boost_PowerLaw2Spline"]
    assert old["obs_sigma_tecu"] == 5.0 and old["roi_radius_km"] == 2000.0


def test_cli_inventory_check_import(tmp_path, capsys):
    from Postprocessing.run_evaluation.cli import main
    root = _tree(tmp_path)
    store = str(tmp_path / "db")
    main(["init", "--store", store])
    main(["inventory", "--store", store, "--roots", str(root), "--deep"])
    out = tmp_path / "check.xlsx"
    main(["registry", "check", str(out), "--store", store])
    assert "unregistered" in capsys.readouterr().out and out.exists()
    main(["registry", "import", str(out), "--reason", "coworkers' sheet", "--store", store])
    db = engine.Database.open(store)
    assert len(db.registry) == 2
    main(["registry", "export", str(tmp_path / "reg.yaml"), "--store", store])
    assert R.load_registry_file(tmp_path / "reg.yaml") == db.registry
    # extraction + table: boost settings appear only on boosted rows
    engine.extract(db, [root], ["status"], **QUIET)
    wide, _ = engine.table(engine.Database.open(store), ["status"])
    b = wide[wide.condition == "boosted"]
    n = wide[wide.condition == "no_boost"]
    assert (b["boost_amplitude"] == 0.3).all() and n["boost_amplitude"].isna().all()
