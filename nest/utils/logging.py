"""Append-only JSON-lines logger for training runs."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class JsonlLogger:
    """Writes one JSON object per line. Safe for crash recovery."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # Seed the file with a schema banner.
        if not self.path.exists():
            self._write({"event": "open", "schema": "nest-train-log-1.0",
                         "ts": time.time()})

    def log(self, event: str, **payload: Any) -> None:
        record = {"event": event, "ts": time.time(), **payload}
        self._write(record)

    def _write(self, record: dict[str, Any]) -> None:
        with self.path.open("a") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
