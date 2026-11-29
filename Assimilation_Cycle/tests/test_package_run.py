from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from Assimilation_Cycle import package_run


class TestSafePlot:
    def test_returns_figure_on_success(self):
        fig = plt.figure()
        assert package_run._safe_plot(lambda: fig) is fig
        plt.close(fig)

    def test_returns_none_and_does_not_raise_on_failure(self):
        def _boom():
            raise ValueError("synthetic plot-construction failure")

        assert package_run._safe_plot(_boom) is None


class TestSavefig:
    def test_none_is_a_noop(self, tmp_path):
        package_run._savefig(None, tmp_path / "nothing.png")
        assert not (tmp_path / "nothing.png").exists()

    def test_writes_a_real_figure(self, tmp_path):
        fig = plt.figure()
        plt.plot([0, 1], [0, 1])
        out = tmp_path / "sub" / "plot.png"
        package_run._savefig(fig, out)
        assert out.exists()

    def test_rendering_failure_does_not_raise_and_still_closes_figure(self, tmp_path, monkeypatch):
        """Regression test for the 2026-11-28 investigation: cartopy defers
        clipping its feature geometries (land/ocean/coastline, gridlines)
        against the axes extent to *draw* time, which ``bbox_inches="tight"``
        forces during ``fig.savefig(...)`` itself -- not during plot
        construction, which ``_safe_plot`` alone does not cover. A failure
        raised from ``savefig`` (e.g. a GEOS ``LinearRing`` exception) must
        not propagate and must still close the figure."""
        fig = plt.figure()
        n_open_before = len(plt.get_fignums())

        def _boom(*args, **kwargs):
            raise RuntimeError("synthetic GEOS/cartopy rendering failure")

        monkeypatch.setattr(fig, "savefig", _boom)

        package_run._savefig(fig, tmp_path / "unrendered.png")

        assert not (tmp_path / "unrendered.png").exists()
        assert len(plt.get_fignums()) == n_open_before - 1
