from datetime import timedelta

import pytest

from core.dispatch import file_digest, package_manifest, read_batch, save_batch, score_48h
from core.llm_router.reservoir import reservoir_status
from core.models import Decision, DispatchManifest, Metrics48hRecord
from core.storage import read_model, write_json


def prepare(root, item):
    manifest = root / "input" / "manifest.json"
    write_json(manifest, item.model_dump(mode="json"))
    (manifest.parent / "final.mp4").write_bytes(b"test-movie")
    return manifest


def test_portable_package_and_uniqueness(workspace, manifest):
    src = prepare(workspace, manifest)
    dist = workspace / "dist"
    folder = package_manifest(src, dist)
    assert folder == dist / manifest.publish_start.date().isoformat() / "c3_a/douyin/rf_video_01"
    assert {p.name for p in folder.iterdir()} == {"copy.txt", "manifest.json", "video.mp4"}
    copy = (folder / "copy.txt").read_text(encoding="utf-8")
    assert all(
        t in copy
        for t in (
            manifest.title,
            manifest.description,
            manifest.pinned_comment,
            "#光学 #镜头",
            manifest.publish_start.isoformat(),
        )
    )
    receipt = read_model(folder / "manifest.json", DispatchManifest)
    assert receipt.video_path == "video.mp4"
    assert receipt.sha256 == file_digest(folder / "video.mp4")
    with pytest.raises(ValueError, match="已分发"):
        package_manifest(src, dist)
    reuse = manifest.model_copy(update={"video_id": "new", "platform": "bilibili"})
    with pytest.raises(ValueError, match="已分发"):
        package_manifest(prepare(workspace, reuse), dist)
    assert len(list(dist.rglob("manifest.json"))) == 1


def test_failed_copy_is_never_visible(workspace, manifest):
    manifest.sha256 = "0" * 64
    path = prepare(workspace, manifest)
    with pytest.raises(ValueError, match="校验和"):
        package_manifest(path, workspace / "dist")
    assert not list((workspace / "dist").rglob("manifest.json"))
    (path.parent / "final.mp4").write_bytes(b"")
    with pytest.raises(ValueError, match="非空"):
        package_manifest(path, workspace / "dist")


def test_inventory_only_pending_packages(workspace, settings, manifest, metric):
    folder = package_manifest(prepare(workspace, manifest), workspace / "dist")
    state = reservoir_status(workspace, settings)
    assert len(state["rows"]) == len(state["shortages"]) == 24
    active = [r for r in state["rows"] if r["available"]]
    assert len(active) == 1 and active[0]["shortage"] == active[0]["target"] - 1
    assert not state["invalid"]
    expired = reservoir_status(workspace, settings, now=manifest.publish_end + timedelta(seconds=1))
    assert not any(r["available"] for r in expired["rows"])
    save_batch(score_48h([metric], settings.scoring), workspace / "data/metrics")
    assert not any(r["available"] for r in reservoir_status(workspace, settings)["rows"])
    (folder / "manifest.json").write_text("bad", encoding="utf-8")
    assert len(reservoir_status(workspace, settings)["invalid"]) == 1


def test_campaign_and_organic_scoring(metric, settings):
    def row(video_id, **kwargs):
        return Metrics48hRecord.model_validate(
            {**metric.model_dump(), "video_id": video_id, **kwargs}
        )

    records = [
        row("a", views=200),
        row("b"),
        row("c", views=60000, interactions=6000, new_followers=1200),
        row("d", campaign=True, elapsed_hours=0),
        row("e", completion_rate=0.05),
    ]
    decisions = {x.video_id: x.decision for x in score_48h(records, settings.scoring)}
    assert decisions == {
        "a": Decision.ORGANIC,
        "b": Decision.SMALL,
        "c": Decision.HEAVY,
        "d": Decision.CAMPAIGN,
        "e": Decision.ORGANIC,
    }
    assert records[0].decision is None
    assert decisions == {x.video_id: x.decision for x in score_48h(records[::-1], settings.scoring)}


def test_viral_requires_quality_and_top_requires_signal(metric, settings):
    zero = metric.model_copy(
        update={
            "views": 100000,
            "completion_rate": 0,
            "retention_5s": 0,
            "interactions": 0,
            "new_followers": 0,
        }
    )
    assert score_48h([zero], settings.scoring)[0].decision == Decision.ORGANIC


def test_ties_batch_validation_and_ledger(tmp_path, metric, settings):
    a = metric.model_copy(update={"video_id": "a"})
    b = metric.model_copy(update={"video_id": "b"})
    assert score_48h([b, a], settings.scoring)[1].decision == Decision.SMALL
    for invalid in ([], [a, a], [a, b.model_copy(update={"batch_id": "b2"})]):
        with pytest.raises(ValueError):
            score_48h(invalid, settings.scoring)
    result = score_48h([b, a], settings.scoring)
    path = save_batch(result, tmp_path)
    assert read_batch(path) == result
    assert save_batch(result, tmp_path) == path
    with pytest.raises(ValueError, match="已有"):
        save_batch(result[:1], tmp_path)
