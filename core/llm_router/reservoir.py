"""Count ready, unexpired, undispatched packages once per persona and platform."""

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

from core.config import Settings
from core.dispatch import read_batch
from core.models import DispatchManifest
from core.storage import read_model


def reservoir_status(root: Path, settings: Settings, *, now: datetime | None = None) -> dict:
    now = now or datetime.now(UTC)
    inventory = Counter()
    dist = root / "dist"
    published = {
        r.video_id for path in (root / "data/metrics").glob("*.json") for r in read_batch(path)
    }
    seen = set()
    invalid = []
    for path in sorted(dist.glob("*/*/*/*/manifest.json")):
        directory = path.parent
        if directory.name.startswith(".") or (directory / "published.json").exists():
            continue
        try:
            item = read_model(path, DispatchManifest)
            if item.video_id in published or item.publish_end <= now:
                continue
            if (
                directory.relative_to(dist).parts
                != (
                    item.publish_start.date().isoformat(),
                    item.persona_id,
                    item.platform,
                    item.video_id,
                )
                or item.persona_id not in settings.personas
                or item.video_path != "video.mp4"
                or not item.sha256
                or item.sha256 in seen
                or not all(
                    (directory / f).is_file() and (directory / f).stat().st_size
                    for f in ["copy.txt", "video.mp4"]
                )
            ):
                raise ValueError("不完整、重复或路径不符")
            seen.add(item.sha256)
            inventory[item.persona_id, item.platform] += 1
        except (ValueError, OSError):
            invalid.append(str(path.relative_to(dist)))
    rows = []
    for name, persona in settings.personas.items():
        for platform, target in persona.reservoir.items():
            available = inventory[name, platform]
            rows.append(
                {
                    "persona_id": name,
                    "platform": platform,
                    "available": available,
                    "target": target,
                    "shortage": max(0, target - available),
                }
            )
    return {
        "rows": rows,
        "shortages": sorted((r for r in rows if r["shortage"]), key=lambda r: -r["shortage"]),
        "invalid": invalid,
    }
