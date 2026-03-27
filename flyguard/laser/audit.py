"""Append-only, tamper-evident audit log of every fire-control decision.

Each record (fire OR abort) is written as a JSON line with a hash chain: each
entry includes the SHA-256 of the previous entry, so any post-hoc deletion or
edit of an interior record breaks the chain and is detectable. This is the
forensic record for a system that can, in principle, cause injury.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import pathlib
from typing import List, Optional

from ..types import FireEvent

GENESIS = "0" * 64


class AuditLog:
    def __init__(self, path: Optional[str | pathlib.Path] = None):
        self.path = pathlib.Path(path) if path else None
        self._prev_hash = GENESIS
        self.records: List[dict] = []
        if self.path and self.path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        for line in self.path.read_text().splitlines():
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            self.records.append(rec)
            self._prev_hash = rec.get("hash", self._prev_hash)

    @staticmethod
    def _hash(payload: dict, prev_hash: str) -> str:
        blob = json.dumps(payload, sort_keys=True) + prev_hash
        return hashlib.sha256(blob.encode()).hexdigest()

    def record(self, event: FireEvent) -> dict:
        payload = dataclasses.asdict(event)
        payload["prev_hash"] = self._prev_hash
        h = self._hash(payload, self._prev_hash)
        rec = {**payload, "hash": h}
        self.records.append(rec)
        self._prev_hash = h
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as f:
                f.write(json.dumps(rec) + "\n")
        return rec

    def verify(self) -> bool:
        """Recompute the hash chain; return True iff intact."""
        prev = GENESIS
        for rec in self.records:
            payload = {k: v for k, v in rec.items() if k != "hash"}
            if payload.get("prev_hash") != prev:
                return False
            if self._hash(payload, prev) != rec["hash"]:
                return False
            prev = rec["hash"]
        return True

    def fire_count(self) -> int:
        return sum(1 for r in self.records if r.get("fired"))

    def abort_count(self) -> int:
        return sum(1 for r in self.records if not r.get("fired"))
