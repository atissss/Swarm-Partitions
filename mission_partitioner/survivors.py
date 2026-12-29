"""Survivor detection, geotagging and supply tracking (no plotting here)."""

import json
import math
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class Survivor:
    id: int
    latitude: float
    longitude: float
    confidence: float
    detected_by: int
    detected_at: str
    supplied: bool = False
    supplied_by: int | None = None
    supplied_at: str | None = None


class SurvivorRegistry:
    """Ground-control record. The report file is rewritten on every change."""

    def __init__(self, to_meters, report_path: str, merge_radius_m: float = 5.0):
        self.to_meters = to_meters
        self.path = Path(report_path)
        self.merge_radius_m = merge_radius_m
        self.survivors: list[Survivor] = []

    def report_detection(self, latitude, longitude, confidence, drone_id) -> tuple[Survivor, bool]:
        """Return (survivor, is_new). Nearby repeat sightings are merged."""
        x, y = self.to_meters.transform(longitude, latitude)
        for s in self.survivors:
            sx, sy = self.to_meters.transform(s.longitude, s.latitude)
            if math.hypot(x - sx, y - sy) <= self.merge_radius_m:
                return s, False
        s = Survivor(len(self.survivors) + 1, latitude, longitude, confidence, drone_id, _now())
        self.survivors.append(s)
        self._write()
        print(f"[GCS] Survivor {s.id} detected by drone {drone_id} at {latitude:.6f}, {longitude:.6f}")
        return s, True

    def mark_supplied(self, survivor: Survivor, drone_id: int) -> None:
        survivor.supplied, survivor.supplied_by, survivor.supplied_at = True, drone_id, _now()
        self._write()
        print(f"[GCS] Survivor {survivor.id} supplied by drone {drone_id}")

    def _write(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"survivors": [asdict(s) for s in self.survivors]}, indent=2))
        tmp.replace(self.path)
