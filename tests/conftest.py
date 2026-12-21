import shutil
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from core.config import load_settings
from core.models import DispatchManifest, Metrics48hRecord, Shot, VideoScript

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    return load_settings(ROOT)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    for name in ("config", "data/topics", "data/fact_packs"):
        shutil.copytree(ROOT / name, tmp_path / name, ignore=shutil.ignore_patterns("*.local"))
    monkeypatch.setenv("OSVF_ROOT", str(tmp_path))
    return tmp_path


@pytest.fixture
def script():
    return VideoScript(
        script_id="rf_video_01",
        persona_id="c3_a",
        platform="douyin",
        topic_id="rf85_spherical",
        segments=[
            Shot(
                segment_id="a",
                narration="滤镜口径八十二毫米，入瞳却小了一圈。",
                visual_type="manim",
                visual_instruction="标注滤镜与入瞳口径",
                duration_ms=4000,
                emotion="好奇",
                rate_pct=3,
            ),
            Shot(
                segment_id="b",
                narration="八十五毫米除以一点二，约七十一毫米。",
                visual_type="hyperframes_motion",
                visual_instruction="高亮入瞳直径公式",
                duration_ms=3800,
                emotion="平静",
            ),
        ],
    )


@pytest.fixture
def manifest():
    start = datetime.now(UTC) + timedelta(days=1)
    return DispatchManifest(
        video_id="rf_video_01",
        persona_id="c3_a",
        platform="douyin",
        video_path="final.mp4",
        title="滤镜口径等于入瞳吗",
        description="两处口径对照",
        tags=["光学", "#镜头"],
        pinned_comment="参数取自原厂规格表。",
        publish_start=start,
        publish_end=start + timedelta(hours=1),
        fingerprint_summary="蓝图皮肤，独立镜头序列",
    )


@pytest.fixture
def metric():
    return Metrics48hRecord(
        batch_id="batch_01",
        video_id="rf_video_01",
        persona_id="c3_a",
        platform="douyin",
        elapsed_hours=48,
        views=1800,
        completion_rate=0.7,
        retention_5s=0.85,
        interactions=140,
        new_followers=24,
    )
