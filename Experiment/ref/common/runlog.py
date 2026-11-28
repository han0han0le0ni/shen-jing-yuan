"""M0-lite: JSONL run log with a JSON sidecar.

    log = RunLog("data/b3/run.jsonl", meta={"experiment": "b3", "master_seed": 303})
    log.write({"n": 1000, "rho": 0.73})
    log.close()

Sidecar `run.meta.json` is written with json.dumps (correct escaping) and
schema tag; path-like values should go through `norm_path` so they are
portable (forward slashes).
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = "m0-lite/1"


def norm_path(path) -> str:
    return Path(path).as_posix()


class RunLog:
    def __init__(self, path, meta: dict):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.meta = dict(meta)
        self.meta.setdefault("schema", SCHEMA)
        self.meta.setdefault("created_utc", datetime.now(timezone.utc).isoformat(timespec="seconds"))
        self.sidecar = self.path.with_suffix(".meta.json")
        self.sidecar.write_text(
            json.dumps(self.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        self._fh = self.path.open("w", encoding="utf-8", newline="\n")
        self._seq = 0

    def write(self, record: dict) -> None:
        row = {"seq": self._seq, **record}
        self._fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._seq += 1

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, *exc) -> None:
        self.close()