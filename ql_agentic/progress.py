from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ProgressEvent:
    timestamp: str
    status: str
    step: str
    message: str
    fields: dict[str, Any]


class ProgressReporter:
    """Emit human-readable progress logs and persist the latest run status."""

    def __init__(self, run_dir: str | Path | None = None, enabled: bool = True) -> None:
        self.enabled = enabled
        self.run_dir = Path(run_dir) if run_dir is not None else None
        self.progress_path = self.run_dir / "progress.jsonl" if self.run_dir is not None else None
        self.status_path = self.run_dir / "status.json" if self.run_dir is not None else None

    def log(self, status: str, step: str, message: str, **fields: Any) -> None:
        if not self.enabled:
            return
        event = ProgressEvent(
            timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            status=status,
            step=step,
            message=message,
            fields=fields,
        )
        self._write_stderr(event)
        self._write_files(event)

    def _write_stderr(self, event: ProgressEvent) -> None:
        suffix = ""
        if event.fields:
            suffix = " " + " ".join(f"{key}={value}" for key, value in event.fields.items())
        print(
            f"[{event.timestamp}] [{event.status}] {event.step}: {event.message}{suffix}",
            file=sys.stderr,
            flush=True,
        )

    def _write_files(self, event: ProgressEvent) -> None:
        if self.run_dir is None:
            return
        self.run_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "timestamp": event.timestamp,
            "status": event.status,
            "step": event.step,
            "message": event.message,
            "fields": event.fields,
        }
        if self.progress_path is not None:
            with self.progress_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(payload, ensure_ascii=False, default=str) + "\n")
        if self.status_path is not None:
            self.status_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
