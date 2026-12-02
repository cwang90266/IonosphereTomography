"""Registered extractors. To add one: write extractors/<name>.py following base.py, add it to _MODULES, add its
parameters to config/postproc_params_defaults.yaml, and add tests. Order: cheap extractors first."""
from . import code_version, context, counts, coverage, hour_rank, peaks, ray_geometry, reductions, status

_MODULES = (status, code_version, counts, ray_geometry, context, coverage, hour_rank, reductions, peaks)
ALL = {m.NAME: m for m in _MODULES}
