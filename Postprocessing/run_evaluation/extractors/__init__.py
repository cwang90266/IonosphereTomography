"""Registered extractors. To add one: write extractors/<name>.py following base.py, add it to _MODULES, add its
parameters to config/postproc_params_defaults.yaml, and add tests. Order: cheap extractors first."""
from . import (code_version, context, convergence, counts, coverage, edp_stats, ensemble_info, hour_rank, peaks, ray_geometry,
               reductions, s10, s11, s11b, s12, s13, status, tec_stats)

_MODULES = (status, code_version, counts, convergence, ray_geometry, context, coverage, hour_rank, reductions,
            ensemble_info, tec_stats, edp_stats, peaks, s10, s12, s13, s11, s11b)
ALL = {m.NAME: m for m in _MODULES}
