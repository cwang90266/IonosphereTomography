"""Parquet store, lock and configuration store."""
from __future__ import annotations

import os

import pandas as pd
import pytest

from Postprocessing.run_evaluation.store import ConfigStore, ParquetStore, StoreLock, StoreLocked


def _rows(run, hour, t, value, n=2):
    return [dict(run_label=run, hour=hour, extracted_utc=t, status="ok", extractor_version="1", input_signature="s",
                 style=f"S{i}", value=value) for i in range(n)]


def test_append_and_latest_wins(tmp_path):
    st = ParquetStore(tmp_path)
    st.append("t", _rows("A", "h1", "2026-01-01T00", 1.0), "s1")
    st.append("t", _rows("A", "h1", "2026-01-02T00", 2.0), "s2")      # re-extraction of the same hour
    st.append("t", _rows("A", "h2", "2026-01-01T00", 3.0), "s1")
    latest = st.read("t")
    assert sorted(latest.loc[latest.hour == "h1", "value"]) == [2.0, 2.0]
    assert len(latest) == 4
    assert len(st.read("t", latest=False)) == 6                          # history kept


def test_new_columns_across_parts(tmp_path):
    st = ParquetStore(tmp_path)
    st.append("t", _rows("A", "h1", "2026-01-01T00", 1.0), "s1")
    rows = _rows("A", "h2", "2026-01-01T00", 1.0)
    for r in rows:
        r["extra"] = "x"
    st.append("t", rows, "s2")
    df = st.read("t")
    assert "extra" in df.columns and df["extra"].isna().sum() == 2


def test_mixed_type_object_column(tmp_path):
    st = ParquetStore(tmp_path)
    rows = _rows("A", "h1", "2026-01-01T00", 1.0)
    rows[0]["message"], rows[1]["message"] = "text", 3.5
    st.append("t", rows, "s1")
    assert set(st.read("t")["message"]) == {"text", "3.5"}


def test_compact_keeps_all_rows(tmp_path):
    st = ParquetStore(tmp_path)
    for i in range(3):
        st.append("t", _rows("A", "h1", f"2026-01-0{i + 1}T00", float(i)), f"s{i}")
    n_files, n_rows = st.compact("t", "sc")
    assert (n_files, n_rows) == (3, 6)
    assert len(list((tmp_path / "tables" / "t").glob("part-*.parquet"))) == 1
    assert len(st.read("t", latest=False)) == 6
    assert set(st.read("t")["value"]) == {2.0}


def test_done_mapping(tmp_path):
    st = ParquetStore(tmp_path)
    st.append("t", _rows("A", "h1", "2026-01-01T00", 1.0), "s1")
    d = st.done("t")
    assert d[("A", "h1")] == {"extractor_version": "1", "input_signature": "s", "status": "ok"}


def test_lock_exclusive_and_stale(tmp_path):
    with StoreLock(tmp_path, "first"):
        with pytest.raises(StoreLocked):
            StoreLock(tmp_path, "second").acquire()
    assert not (tmp_path / "LOCK").exists()
    # a lock left by a dead process on this host
    import json, socket
    (tmp_path / "LOCK").write_text(json.dumps(dict(host=socket.gethostname(), pid=2 ** 22 + 12345)))
    with pytest.raises(StoreLocked, match="stale"):
        StoreLock(tmp_path).acquire()
    lk = StoreLock(tmp_path, break_stale=True)
    lk.acquire()
    assert json.loads((tmp_path / "LOCK").read_text())["pid"] == os.getpid()
    lk.release()


def test_live_lock_not_broken(tmp_path):
    import json, socket
    (tmp_path / "LOCK").write_text(json.dumps(dict(host=socket.gethostname(), pid=os.getpid())))
    with pytest.raises(StoreLocked):
        StoreLock(tmp_path, break_stale=True).acquire()


def test_config_store_versions_and_log(tmp_path):
    cs = ConfigStore(tmp_path)
    h1, ch1 = cs.put("params", {"a": 1}, "first", "s1")
    h1b, ch1b = cs.put("params", {"a": 1}, "again", "s2")
    h2, ch2 = cs.put("params", {"a": 2}, "change a", "s3")
    assert ch1 and not ch1b and ch2 and h1 == h1b and h1 != h2
    assert cs.current_hash("params") == h2
    assert cs.get("params") == {"a": 2} and cs.get("params", h1) == {"a": 1}
    hist = cs.history("params")
    assert list(hist["reason"]) == ["first", "change a"] and hist["previous_hash"].iloc[1] == h1
    with pytest.raises(ValueError):
        cs.put("params", {"a": 3}, "  ", "s4")
    with pytest.raises(ValueError):
        cs.put("nonsense", {}, "x", "s5")
