"""Structured metric logging for collection and training dashboards."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict
from urllib import request
from urllib.error import URLError


class JsonlMetricLogger:
    def __init__(self, path: Path, dashboard_url: str | None = None, run_dir: str | Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.dashboard_url = str(dashboard_url).rstrip("/") if dashboard_url else None
        self.run_dir = str(run_dir) if run_dir is not None else None

    def log(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "ts": time.time(),
            "event_type": str(event_type),
            **payload,
        }
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._post_event(record)

    def log_run_status(self, status: str, **payload: Any) -> None:
        self.log("run_status", {"status": str(status), **payload})

    def _post_event(self, record: Dict[str, Any]) -> None:
        if not self.dashboard_url or not self.run_dir:
            return
        payload = {
            "run_dir": self.run_dir,
            "event": record,
        }
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = request.Request(
            f"{self.dashboard_url}/api/event",
            data=body,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            request.urlopen(req, timeout=0.5).close()
        except (OSError, URLError):
            return
