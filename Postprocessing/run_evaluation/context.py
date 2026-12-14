"""Discovery of staged hour folders, and the per-hour context shared by all extractors.

``HourContext`` loads inputs lazily and caches them, so extractors that need the same expensive input (for
example the forecast/analysis ensembles decoded at the ISR station) share one computation.
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from . import _paths  # noqa: F401  (repository packages on sys.path)
from .config.validation import validation_id

import pandas as pd

HOUR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}_\d{8}$")
CONDITIONS = ("boosted", "no_boost")


def is_run_tree(d: Path) -> bool:
    return d.is_dir() and any(HOUR_RE.match(c.name) and c.is_dir() for c in d.iterdir())


def find_run_trees(roots) -> list[Path]:
    """Each root is either a run folder itself or a folder holding run folders side by side. Only these two
    levels are listed: the tool never walks a whole tree (which hangs on network/Drive mounts)."""
    trees = []
    for r in roots:
        r = Path(r)
        if not r.is_dir():
            raise FileNotFoundError(f"results root not found: {r}")
        if is_run_tree(r):
            trees.append(r)
        else:
            trees += sorted(d for d in r.iterdir() if is_run_tree(d))
    return trees


def hour_dirs(tree: Path, hours=None) -> list[Path]:
    out = sorted(c for c in tree.iterdir() if c.is_dir() and HOUR_RE.match(c.name))
    return [h for h in out if not hours or h.name in hours]


@dataclass
class Shared:
    """Inputs shared by all hours of one session."""
    params: dict
    registry: dict = field(default_factory=dict)
    validation: dict = field(default_factory=dict)       # stored validation list (with content hashes)
    center_tolerance_deg: float = 0.5
    store_root: Path | None = None                       # database folder (Tier R mirror); None in tests
    code_commit: str = ""
    params_hash: str = ""
    versions: dict = field(default_factory=dict)         # {extractor: version key} of the session
    _datasets: dict = field(default_factory=dict)

    def stations(self, kind: str) -> list[dict]:
        return [s for s in self.validation.get("stations", []) if s["type"] == kind]

    def station_products(self) -> dict:
        """Validation products per station code (ISR with valid gates and u_g, ionosondes, H8 calibration),
        built once per session (profiles.station_products)."""
        if "_products" not in self._datasets:
            from .profiles import station_products
            self._datasets["_products"] = station_products(self.validation, self.params)
        return self._datasets["_products"]

    def station_points(self) -> list[dict]:
        """[{code, type, id, lat, lon}] of all validation stations (coordinates read once per session)."""
        if "_points" not in self._datasets:
            from .config.validation import station_coords
            self._datasets["_points"] = station_coords(self.validation)
        return self._datasets["_points"]

    def obs_sigma(self, run_label: str) -> tuple[float | None, str]:
        """(observation error sigma in TECU, source): the registry value, else the folder-name suggestion."""
        v = (self.registry.get(run_label) or {}).get("obs_sigma_tecu")
        if v is not None:
            return float(v), "registry"
        from .inventory import label_suggestions
        v = label_suggestions(run_label).get("obs_sigma_tecu")
        return (float(v), "folder name") if v is not None else (None, "unknown")

    def dataset(self, entry: dict):
        """Loaded validation dataset for a station entry (loaded once per session)."""
        if entry["id"] not in self._datasets:
            from Assimilation_Cycle.isr_comparison import load_ionosonde_dataset, load_isr_dataset
            loader = load_isr_dataset if entry["type"] == "isr" else load_ionosonde_dataset
            self._datasets[entry["id"]] = loader(entry["path"])
        return self._datasets[entry["id"]]


class HourContext:
    def __init__(self, hour_dir: Path, shared: Shared):
        self.hour_dir = Path(hour_dir)
        self.tree = self.hour_dir.parent
        self.run_label = self.tree.name
        self.hour = self.hour_dir.name
        self.shared = shared
        self.registry_entry = shared.registry.get(self.run_label)
        self.used_validation: set[str] = set()       # validation_ids actually used for this hour
        self._recon: dict = {}

    # ---- parameters ----------------------------------------------------------------------
    def param(self, name: str):
        return self.shared.params[name]

    # ---- cheap metadata ------------------------------------------------------------------
    @cached_property
    def window(self) -> tuple[pd.Timestamp, pd.Timestamp]:
        from Postprocessing.tabulate_nmf2_hmf2 import parse_hour_dir
        return parse_hour_dir(self.hour)

    @cached_property
    def input_signature(self) -> str:
        """Changes when the hour folder is (re)written: size and time of its summary files and the
        number of entries in each condition folder. For a folder of the database's Tier R mirror (no run
        files), the size and time of every product in it."""
        parts = []
        if self.is_mirror:
            for p in sorted(self.hour_dir.glob("*.nc")):
                st = p.stat()
                parts.append(f"{p.name}:{st.st_size}:{int(st.st_mtime)}")
            return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]
        for name in ("hourly_summary.csv", "mode_timing.csv", *CONDITIONS):
            p = self.hour_dir / name
            if p.exists():
                st = p.stat()
                parts.append(f"{name}:{st.st_size}:{int(st.st_mtime)}" if p.is_file() else
                             f"{name}:{len(list(p.iterdir()))}")
        return hashlib.md5("|".join(parts).encode()).hexdigest()[:12]

    @cached_property
    def is_mirror(self) -> bool:
        """True for an hour folder of the database's Tier R mirror (<store>/reductions/<run>/<hour>)."""
        return not (self.hour_dir / "hourly_summary.csv").exists() and any(self.hour_dir.glob("*.nc"))

    def reduction_keys(self) -> list[tuple[str, str, Path]]:
        """[(condition, style, path)] of the Tier R products available for this hour (staged postproc/ or
        the database mirror)."""
        d = self.hour_dir if self.is_mirror else self.hour_dir / "postproc" / "reductions"
        out = []
        for p in sorted(d.glob("*.nc")) if d.exists() else []:
            cond = next((c for c in CONDITIONS if p.stem.startswith(c + "_")), None)
            if cond:
                out.append((cond, p.stem[len(cond) + 1:], p))
        return out

    def signature_for(self, mod) -> str:
        """Input signature for an extractor: Tier M extractors depend on the Tier R products (names and contents
        via size and modification time, read fresh because 'reductions' may have just rewritten them); the others
        on the hour folder (input_signature)."""
        if getattr(mod, "TIER", "raw") != "M":
            extra = getattr(mod, "signature_extra", None)    # inputs outside the hour folder (e.g. registry sigma)
            return self.input_signature + (f"+{extra(self)}" if extra else "")
        parts = []
        for cond, style, p in self.reduction_keys():
            st = p.stat()
            parts.append(f"{cond}_{style}:{st.st_size}:{st.st_mtime_ns}")
        return "R:" + hashlib.md5("|".join(parts).encode()).hexdigest()[:12]

    def read_csv(self, name: str) -> pd.DataFrame | None:
        p = self.hour_dir / name
        return pd.read_csv(p) if p.exists() else None

    @cached_property
    def conditions(self) -> list[str]:
        return [c for c in CONDITIONS if (self.hour_dir / c).is_dir()]

    def edp_path(self, condition: str) -> Path | None:
        hits = sorted((self.hour_dir / condition).glob("*_edp_samples.nc"))
        return hits[0] if hits else None

    def prefix(self, condition: str) -> str | None:
        p = self.edp_path(condition)
        return p.name[: -len("_edp_samples.nc")] if p else None

    def styles(self, condition: str, complete_only: bool = True) -> list[str]:
        """Styles with a *_parameterized.nc; ``complete_only`` also requires saved ensemble batches."""
        pre = self.prefix(condition)
        if pre is None:
            return []
        d = self.hour_dir / condition
        out = []
        for p in sorted(d.glob(f"{pre}_*_parameterized.nc")):
            s = p.name[len(pre) + 1: -len("_parameterized.nc")]
            if not complete_only or list((d / f"{pre}_{s}_ensembles").glob("ensemble_batch_*.nc")):
                out.append(s)
        return out

    @cached_property
    def center(self) -> tuple[float | None, float | None]:
        from Postprocessing.tabulate_nmf2_hmf2 import _edp_attrs
        for c in self.conditions:
            p = self.edp_path(c)
            if p is not None:
                a = _edp_attrs(p)
                return a["center_lat"], a["center_lon"]
        return None, None

    # ---- validation stations -------------------------------------------------------------
    def _match(self, kind: str):
        """(entry, dataset) of the station of this kind at the run's centre, or (None, None)."""
        lat, lon = self.center
        if lat is None:
            return None, None
        tol = self.shared.center_tolerance_deg
        for entry in self.shared.stations(kind):
            ds = self.shared.dataset(entry)
            if abs(ds.station.lat - lat) <= tol and abs(ds.station.lon - lon) <= tol:
                return entry, ds
        return None, None

    @cached_property
    def isr(self):
        return self._match("isr")

    @cached_property
    def ionosonde(self):
        return self._match("ionosonde")

    def use_validation(self, entry: dict | None) -> None:
        if entry is not None:
            self.used_validation.add(validation_id(entry))

    # ---- expensive, cached ---------------------------------------------------------------
    @cached_property
    def geometry(self):
        """Rays, grid, sparse operator and prior spread of the hour (geometry.HourGeometry), shared by the
        hour-level extractors."""
        from .geometry import HourGeometry
        return HourGeometry(self)

    def reconstruction(self, condition: str, style: str):
        """Forecast/analysis ensembles decoded at the ISR station (or the run centre), per batch
        (``Assimilation_Cycle.isr_comparison._build_batch_isr_matches_from_saved``), cached per hour."""
        key = (condition, style)
        if key not in self._recon:
            from Assimilation_Cycle.isr_comparison import _build_batch_isr_matches_from_saved
            from Postprocessing.tabulate_nmf2_hmf2 import _empty_isr_dataset
            isr_entry, isr = self.isr
            iono_entry, iono = self.ionosonde
            if isr is not None:
                lat, lon, ds = isr.station.lat, isr.station.lon, isr
            else:
                lat, lon = self.center
                ds = _empty_isr_dataset(lat, lon)
            self._recon[key] = _build_batch_isr_matches_from_saved(
                self.hour_dir / condition / f"{self.prefix(condition)}_{style}", ds, lat, lon, ionosonde=iono)
        return self._recon[key]
