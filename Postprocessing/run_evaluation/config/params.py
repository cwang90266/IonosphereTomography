"""Processing parameters (plan Section 4.5).

The schema (names, defaults, units, descriptions, needs_staging) is ``postproc_params_defaults.yaml``. A
parameter *set* is a flat mapping name -> value stored in the database (ConfigStore kind ``params``). Each
extractor declares the parameters it uses; its version key includes a hash of exactly those values, so a
change to one parameter makes only the dependent rows stale.
"""
from __future__ import annotations

from pathlib import Path

import yaml

from ..store.config_store import canonical_hash

SCHEMA_PATH = Path(__file__).with_name("postproc_params_defaults.yaml")


def load_schema(path: Path = SCHEMA_PATH) -> dict[str, dict]:
    with open(path) as f:
        schema = yaml.safe_load(f) or {}
    for name, spec in schema.items():
        if not isinstance(spec, dict) or "default" not in spec:
            raise ValueError(f"{path}: parameter {name!r} needs a 'default'")
    return schema


def defaults(schema: dict[str, dict] | None = None) -> dict:
    schema = schema or load_schema()
    return {name: spec["default"] for name, spec in schema.items()}


def coerce(name: str, value, schema: dict[str, dict]):
    """Convert a value (e.g. a command-line string) to the type of the parameter's default."""
    if name not in schema:
        raise KeyError(f"unknown parameter {name!r}")
    default = schema[name]["default"]
    if isinstance(value, str) and not isinstance(default, str):
        if isinstance(default, bool):
            low = value.strip().lower()
            if low not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError(f"{name}: expected true/false, got {value!r}")
            return low in ("true", "1", "yes")
        if isinstance(default, int):
            return int(value)
        if isinstance(default, float):
            return float(value)
        if isinstance(default, list) or default is None:     # null default: optional number (or null again)
            return yaml.safe_load(value)
    return value


def validate(params: dict, schema: dict[str, dict] | None = None) -> dict:
    """Return the complete, typed parameter set: unknown names are errors, missing names get defaults."""
    schema = schema or load_schema()
    unknown = sorted(set(params) - set(schema))
    if unknown:
        raise KeyError(f"unknown parameter(s): {unknown}")
    out = defaults(schema)
    for k, v in params.items():
        out[k] = coerce(k, v, schema)
    return out


def subset_hash(params: dict, names) -> str:
    """Hash of the values of ``names`` only ('-' when an extractor uses no parameters)."""
    names = sorted(names)
    return canonical_hash({n: params[n] for n in names}) if names else "-"
