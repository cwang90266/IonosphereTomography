"""Single-writer lock for a database folder (plan Section 4.6.4).

The lock is a file ``<store>/LOCK`` created atomically (O_EXCL) holding the owner's host, pid, start time and
command. Only one writing session (extract, params/registry/validation changes, compact) may hold it. A lock
left behind by a killed session is detected (same host, process gone) and can be removed with
``break_stale=True``; a lock held by a live process or by another host is never broken automatically.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import socket
from pathlib import Path


class StoreLocked(RuntimeError):
    pass


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class StoreLock:
    def __init__(self, root: str | Path, command: str = "", break_stale: bool = False):
        self.path = Path(root) / "LOCK"
        self.command = command
        self.break_stale = break_stale
        self.held = False

    def holder(self) -> dict | None:
        try:
            return json.loads(self.path.read_text())
        except (FileNotFoundError, json.JSONDecodeError):
            return None

    def is_stale(self, info: dict | None) -> bool:
        return bool(info) and info.get("host") == socket.gethostname() and not _pid_alive(int(info.get("pid", -1)))

    def acquire(self) -> None:
        info = dict(host=socket.gethostname(), pid=os.getpid(), command=self.command,
                    started_utc=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        for _ in range(2):
            try:
                fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            except FileExistsError:
                other = self.holder()
                if self.break_stale and self.is_stale(other):
                    self.path.unlink(missing_ok=True)
                    continue
                hint = (" It looks stale (that process no longer exists); rerun with --break-stale-lock."
                        if self.is_stale(other) else "")
                raise StoreLocked(f"database is locked by {other}.{hint}") from None
            with os.fdopen(fd, "w") as f:
                json.dump(info, f)
            self.held = True
            return
        raise StoreLocked("could not acquire the database lock")

    def release(self) -> None:
        if self.held:
            self.path.unlink(missing_ok=True)
            self.held = False

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
