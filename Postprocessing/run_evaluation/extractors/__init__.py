"""Registered extractors. To add one: write extractors/<name>.py following base.py, add it to _MODULES, add its
parameters to config/postproc_params_defaults.yaml, and add tests."""
from . import peaks, status

_MODULES = (status, peaks)
ALL = {m.NAME: m for m in _MODULES}
