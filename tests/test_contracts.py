import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from core.config import load_settings, read_yaml
from core.models import (
    CONTRACTS,
    AudioTimeline,
    DispatchManifest,
    FactPack,
    Metrics48hRecord,
    VideoScript,
    export_schemas,
)
from core.quality_gate.topics import check_facts, load_topics
from core.storage import read_model, write_json

ROOT = Path(__file__).resolve().parents[1]


def test_export_matches_committed_structure(tmp_path):
    paths = export_schemas(tmp_path)
    assert len(paths) == len(CONTRACTS) == 8
    for p in paths:
        doc = json.loads(p.read_text(encoding="utf-8"))
        saved = json.loads((ROOT / "schemas" / p.name).read_text(encoding="utf-8"))
        assert doc["additionalProperties"] is False
        # Some Pydantic releases vary titles and $defs metadata.
        assert doc["properties"].keys() == saved["properties"].keys()
        assert doc["required"] == saved["required"]


def test_real_facts_linked(workspace, settings):
    facts = check_facts(workspace, load_topics(workspace, settings))
    rf = facts["sample_rf85_spherical"]
    assert len(rf.sources) == 2
    assert rf.parameters[-1].value == pytest.approx(85 / 1.2, abs=0.01)


@pytest.mark.parametrize(
    "injection",
    [
        {"script": "拍一条"},
        {"narration": "不可入库"},
        {"subject": "大家好欢迎来到实验室"},
        {"physical_bounds": ["今天我们来聊一下光圈"]},
        {"physical_bounds": ["光阑在这里。再看右边。"]},
        {"subject": "这" * 97},
        {"voiceover": []},
    ],
)
def test_no_script_fields_or_prose(workspace, injection):
    path = workspace / "data/fact_packs/sample_rf85_spherical.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    with pytest.raises(ValidationError):
        FactPack.model_validate({**data, **injection})


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("value", "你知道光阑的作用吗"),
        ("source_id", "unknown"),
        ("spoken_text", "禁写句子"),
    ],
)
def test_nested_fact_rejections(workspace, key, value):
    path = workspace / "data/fact_packs/sample_rf85_spherical.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data["parameters"][0][key] = value
    with pytest.raises(ValidationError):
        FactPack.model_validate(data)


def test_missing_fact_link(workspace, settings):
    path = workspace / "data/fact_packs/sample_rf85_spherical.json"
    item = read_model(path, FactPack)
    write_json(path, {**item.model_dump(mode="json"), "topic_id": "other"})
    with pytest.raises(ValueError, match="引用"):
        check_facts(workspace, load_topics(workspace, settings))


@pytest.mark.parametrize("field", ["../video", "C:\\secret", "a/b", "CON", "nul", "."])
def test_portable_paths(manifest, field):
    with pytest.raises(ValidationError):
        DispatchManifest.model_validate({**manifest.model_dump(), "video_id": field})


def test_segment_and_clock_constraints(script, manifest, metric):
    with pytest.raises(ValidationError):
        VideoScript.model_validate({**script.model_dump(), "segments": script.segments * 2})
    with pytest.raises(ValidationError):
        DispatchManifest.model_validate(
            {**manifest.model_dump(), "publish_end": manifest.publish_start}
        )
    with pytest.raises(ValidationError):
        VideoScript.model_validate({**script.model_dump(), "created_at": "2026-11-13T12:00:00"})
    for invalid in ({"elapsed_hours": 47.99}, {"completion_rate": 1.1}, {"views": 0}):
        with pytest.raises(ValidationError):
            Metrics48hRecord.model_validate({**metric.model_dump(), **invalid})


def test_timeline_spans():
    span = {"segment_id": "a", "text": "光圈", "start_ms": 0, "end_ms": 1000}
    data = {
        "script_id": "s",
        "audio_path": "file.wav",
        "duration_ms": 1000,
        "segments": [span],
        "words": [span],
    }
    AudioTimeline.model_validate(data)
    for invalid in (
        {"duration_ms": 999},
        {"words": [span, span]},
        {"words": [{**span, "segment_id": "b"}]},
        {"segments": [{**span, "end_ms": 0}]},
    ):
        with pytest.raises(ValidationError):
            AudioTimeline.model_validate({**data, **invalid})


@pytest.mark.parametrize(
    ("file", "before", "after"),
    [
        ("models.yaml", "[gemini, gpt-6.3-astra]", "[dsf, gemini]"),
        ("models.yaml", "model: deepseek-flash", "model: another-model"),
        ("platforms.yaml", "right: 0.15", "right: 0.01"),
        ("platforms.yaml", "width: 1920", "width: 1090"),
        ("personas/c3_a.yaml", "category: c3", "category: c1"),
        ("personas/c3_a.yaml", "mentions: 8", "mentions: 11"),
        ("banned_phrases.yaml", "ngram: 4", "ngram: 0"),
        ("banned_phrases.yaml", "首先", "[首先"),
        ("optics_pronunciation.yaml", "lan2", "bad"),
        ("scoring.yaml", "completion: 0.35", "completion: 0.99"),
    ],
)
def test_invalid_configuration_fails(workspace, file, before, after):
    path = workspace / "config" / file
    body = path.read_text(encoding="utf-8")
    assert before in body
    path.write_text(body.replace(before, after), encoding="utf-8")
    with pytest.raises(ValueError):
        load_settings(workspace)


def test_duplicate_yaml_key(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text("a: 1\na: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复"):
        read_yaml(path)
