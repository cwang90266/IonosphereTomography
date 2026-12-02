"""Milestone M5: S6 plot reader, S9 peak rules, S7/S8 measures, S2-S5 statistics."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from Postprocessing.run_evaluation import profiles as PR
from Postprocessing.run_evaluation.convergence_plot import convergence_from_plot, read_bars
from Postprocessing.run_evaluation.extractors.tec_stats import _stats

P = dict({"peaks.e_bottom_km": 90.0, "peaks.e_top_km": 150.0, "peaks.f_top_km": 450.0,
          "peaks.e_valley_top_km": 200.0, "peaks.e_min_prominence_dex": 0.05})


# ---- S6 ---------------------------------------------------------------------------------------------
def _plot(tmp_path, rates, n_batches=1):
    import matplotlib
    matplotlib.use("Agg")
    from Assimilation_Cycle.output import plot_style_comparison_summary
    res = {}
    for s, g in rates.items():
        k = round(g * n_batches)
        outs = [SimpleNamespace(diagnostics=SimpleNamespace(converged=i < k),
                                rmse_reduction=SimpleNamespace(rmse_analysis=5.0)) for i in range(n_batches)]
        res[s] = (SimpleNamespace(batch_outcomes=outs), 1000, 100.0)
    fig = plot_style_comparison_summary(res)
    p = tmp_path / "x_style_comparison.png"
    fig.savefig(p, dpi=128)
    return p


def test_plot_reader_all_converged_and_one_failing(tmp_path):
    styles = ["ANCHOR", "PCA_3D_10ex", "PCA_1D_10ex", "SPLINE"]
    r = convergence_from_plot(_plot(tmp_path, dict.fromkeys(styles, 1.0)), styles, 1)
    assert [x["converged_rate"] for x in r] == [1.0] * 4
    p = _plot(tmp_path, {"ANCHOR": 1.0, "PCA_3D_10ex": 0.0, "PCA_1D_10ex": 1.0, "SPLINE": 1.0})
    assert [x["converged_rate"] for x in convergence_from_plot(p, styles, 1)] == [1.0, 0.0, 1.0, 1.0]


def test_plot_reader_fractional_rates(tmp_path):
    styles = ["A", "B", "C"]
    h = read_bars(_plot(tmp_path, {"A": 1.0, "B": 0.5, "C": 0.25}, n_batches=4), 3)["heights"]
    assert h[0] == pytest.approx(1 / 1.05, abs=0.01)
    assert h[1] / h[0] == pytest.approx(0.5, abs=0.02) and h[2] / h[0] == pytest.approx(0.25, abs=0.02)
    r = convergence_from_plot(_plot(tmp_path, {"A": 1.0, "B": 0.5, "C": 0.25}, n_batches=4), styles, 4)
    assert r[1]["source"] == "plot_relative" and r[1]["converged_rate_relative"] == pytest.approx(0.5, abs=0.02)


def test_plot_reader_single_style(tmp_path):
    assert convergence_from_plot(_plot(tmp_path, {"SPLINE": 1.0}), ["SPLINE"], 1)[0]["converged_rate"] == 1.0


# ---- S9 ---------------------------------------------------------------------------------------------
Z = np.arange(90.0, 600.0, 4.5)


def chapman(z, nm, hm, H):
    y = (z - hm) / H
    return nm * np.exp(0.5 * (1 - y - np.exp(-y)))


def test_clear_e_layer():
    n = chapman(Z, 1e12, 300, 50) + chapman(Z, 1.5e11, 110, 8)
    pk = PR.peaks(Z, n, P)
    assert pk["e_peak_type"] == "layer" and 105 < pk["hmE"] < 115 and pk["e_prominence_dex"] >= 0.05
    assert pk["f_peak_type"] == "peak" and 295 < pk["hmF2"] < 305


def test_no_e_layer_gives_max_in_range():
    pk = PR.peaks(Z, chapman(Z, 1e12, 300, 50), P)
    assert pk["e_peak_type"] == "max_in_range" and pk["hmE"] == pytest.approx(Z[Z <= 150][-1])


def test_edge_maximum_gives_missing_f2():
    pk = PR.peaks(Z, 1e10 * np.exp(Z / 100), P)              # rising to the top of the F range
    assert np.isnan(pk["NmF2"]) and pk["f_peak_type"] == "edge"


def test_small_wiggle_is_not_a_layer():
    n = chapman(Z, 1e12, 300, 50) * (1 + 0.02 * np.sin(Z / 3))
    assert PR.peaks(Z, n, P)["e_peak_type"] == "max_in_range"


# ---- S7 / S8 ----------------------------------------------------------------------------------------
def test_edp_measures_and_shape_normalisation():
    obs = chapman(Z, 1e12, 300, 50)
    model = 2 * obs                                           # same shape, double density
    m = PR.edp_measures(Z, model, obs, [150.0, 450.0], peak_model=2e12, peak_obs=1e12,
                        u=np.full(Z.size, 0.1), rel_sigma=np.full(Z.size, 0.2))
    a = m["all"]
    assert a["bias_log"] == pytest.approx(np.log10(2)) and a["rmse_log"] == pytest.approx(np.log10(2))
    assert a["relrmse"] == pytest.approx(100) and a["chi_log"] == pytest.approx(np.log10(2) / 0.1)
    assert a["shape_rmse"] == pytest.approx(0, abs=1e-12) and a["shape_rmse_log"] == pytest.approx(0, abs=1e-12)
    assert a["rmse_log_reliable"] == pytest.approx(np.log10(2)) and a["frac_within_2u"] == 0.0
    assert m["E"]["n"] + m["F"]["n"] + m["topside"]["n"] == a["n"]


def test_interp_log10_no_extrapolation():
    v = PR.interp_log10([50.0, 100.0, 1000.0], [60.0, 900.0], [1e10, 1e12])
    assert np.isnan(v[0]) and np.isnan(v[2]) and v[1] == pytest.approx(10 ** (10 + 2 * 40 / 840))


# ---- S4 / S5 ----------------------------------------------------------------------------------------
def test_tec_stats_floor_and_relative():
    y = np.array([0.5, 10.0, 20.0])
    d = np.array([0.5, 1.0, -2.0])
    st = _stats(d, y, np.array([True, True, True]), 1.0)
    assert st["n"] == 3 and st["n_below_floor"] == 1
    assert st["rmse"] == pytest.approx(np.sqrt((0.25 + 1 + 4) / 3)) and st["bias"] == pytest.approx(-0.5 / 3)
    assert st["relrmse"] == pytest.approx(100 * np.sqrt((0.01 + 0.01) / 2))       # floor excludes y = 0.5
    assert st["nrmse"] == pytest.approx(100 * st["rmse"] / np.sqrt(np.mean(y ** 2)))
    st2 = _stats(d, y, np.array([False, False, False]), 1.0)                     # relative TEC: no S5
    assert np.isnan(st2["relrmse"])
