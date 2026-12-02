"""H2-H3: observation counts of the hour, and the composition of the RO set (plan 8.0b, Section 7)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

NAME = "counts"
DESCRIPTION = "H2-H3: RO profiles and TEC rays assimilated in the hour (RO, IGS), and the RO set's composition"
LEVEL = "L2"
TIER = "raw"
VERSION = 1
PARAMS = ()
VALIDATION = ()
NEEDS_DECODE = False
COLUMNS = {
    "n_ro_profiles": ("", "H2: RO profiles assimilated in the hour (accepted_ro_observations.nc)"),
    "n_tec_ro": ("", "H3: RO TEC rays assimilated"),
    "n_tec_igs": ("", "H3: ground (IGS) TEC rays assimilated (0 when none)"),
    "n_tec": ("", "H3: n_tec_ro + n_tec_igs"),
    "n_igs_arcs": ("", "IGS receiver-satellite arcs (0 when none)"),
    "summary_consistent": ("", "true if hourly_summary.csv n_ro_profiles and n_tec_rays agree with the files for every condition"),
    "summary_message": ("", "the disagreements, if any"),
    "ro_by_occ_type": ("", "JSON {occ_type: number of RO profiles}"),
    "ro_by_rec_id": ("", "JSON {rec_id: number of RO profiles}"),
    "ro_by_obs_source": ("", "JSON {obs_source: number of RO profiles}"),
    "n_receivers": ("", "distinct RO receivers (rec_id)"),
    "max_receiver_share": ("", "largest share of the RO profiles from one receiver"),
    "max_receiver": ("", "that receiver"),
}


def _counts(s: pd.Series) -> str:
    return json.dumps({str(k): int(v) for k, v in s.value_counts().sort_index().items()})


def extract(ctx):
    r = ctx.geometry.rays
    ro = r.profiles[r.profiles["source"] == "RO"]
    n_ro, n_tec_ro, n_tec_igs = len(ro), r.n_ro, r.n_igs
    row = dict(n_ro_profiles=n_ro, n_tec_ro=n_tec_ro, n_tec_igs=n_tec_igs, n_tec=n_tec_ro + n_tec_igs,
               n_igs_arcs=int((r.profiles["source"] == "IGS").sum()))
    msgs = []
    hs = ctx.read_csv("hourly_summary.csv")
    if hs is not None:
        for _, h in hs.iterrows():
            if "n_ro_profiles" in h and pd.notna(h["n_ro_profiles"]) and int(h["n_ro_profiles"]) != n_ro:
                msgs.append(f"{h['condition']}: n_ro_profiles {int(h['n_ro_profiles'])} != {n_ro}")
            if "n_tec_rays" in h and pd.notna(h["n_tec_rays"]) and int(h["n_tec_rays"]) != row["n_tec"]:
                msgs.append(f"{h['condition']}: n_tec_rays {int(h['n_tec_rays'])} != {row['n_tec']}")
    row.update(summary_consistent=not msgs, summary_message="; ".join(msgs))
    for col in ("occ_type", "rec_id", "obs_source"):
        row[f"ro_by_{col}"] = _counts(ro[col]) if col in ro else "{}"
    if "rec_id" in ro and n_ro:
        vc = ro["rec_id"].value_counts()
        row.update(n_receivers=int(vc.size), max_receiver_share=float(vc.iloc[0] / n_ro), max_receiver=str(vc.index[0]))
    return [row]
