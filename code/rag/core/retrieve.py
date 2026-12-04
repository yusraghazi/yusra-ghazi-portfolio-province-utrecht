from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Hit:
    id: int
    score: float
    metadata: dict
