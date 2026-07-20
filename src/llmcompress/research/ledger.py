from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class LedgerEvent:
    kind: str
    status: str
    payload: dict[str, Any]
    timestamp_utc: str = ""

    def line(self) -> str:
        data = asdict(self)
        data["timestamp_utc"] = self.timestamp_utc or datetime.now(timezone.utc).isoformat()
        return json.dumps(data, sort_keys=True) + "\n"


def append_event(path: str | os.PathLike[str], event: LedgerEvent) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    existing = p.read_text() if p.exists() else ""
    content = existing + event.line()
    with tempfile.NamedTemporaryFile("w", dir=str(p.parent), delete=False) as tmp:
        tmp.write(content)
        tmp_path = Path(tmp.name)
    tmp_path.replace(p)
