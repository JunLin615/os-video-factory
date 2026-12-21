import json

from typer.testing import CliRunner

from core.audio import EdgeTTSProvider
from core.cli import app
from core.storage import write_json

runner = CliRunner()


def call(*args, code=0):
    result = runner.invoke(app, list(map(str, args)))
    assert result.exit_code == code, (result.stdout, result.exception)
    return result.stdout


def test_inventory_validation_export_doctor(workspace, monkeypatch):
    assert json.loads(call("validate"))["personas"] == 8
    assert len(json.loads(call("reservoir-status", "--json"))["rows"]) == 24
    assert "SHORTAGE" in call("reservoir-status")
    assert len(json.loads(call("export-schemas"))) == 8
    assert (workspace / "schemas/VideoScript.schema.json").exists()
    monkeypatch.setenv("OPENAI_API_KEY", "sensitive-do-not-print")
    monkeypatch.setenv("DASHSCOPE_API_KEY", "sensitive-do-not-print")
    status = call("doctor")
    assert "sensitive-do-not-print" not in status
    assert json.loads(status)["keys"]["OPENAI_API_KEY"] is True
    assert json.loads(status)["keys"]["DASHSCOPE_API_KEY"] is True
    assert json.loads(call("claim", "rf85_spherical", "c3_a"))["claimed_by_persona"] == "c3_a"
    call("claim", "rf85_spherical", "c3_b", code=1)


def test_validate_blocks_out_of_band_prose(workspace):
    path = workspace / "data/fact_packs/sample_rf85_spherical.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    write_json(path, {**data, "script": "今天我们来聊一下"})
    call("validate", code=1)


def test_check_archive_tts_and_blocked_copy(workspace, script, monkeypatch):
    path = workspace / "input.json"
    write_json(path, script.model_dump(mode="json"))
    assert json.loads(call("check-script", path, "--archive"))["passed"]
    assert json.loads(call("validate"))["scripts"] == 1

    async def segment(self, shot):
        return bytes(48000), [
            {"type": "WordBoundary", "offset": 0, "duration": 2000000, "text": "镜头"}
        ]

    monkeypatch.setattr(EdgeTTSProvider, "_segment", segment)
    result = json.loads(call("tts", path, "--out", workspace / "voice"))
    assert result["words"] == 2 and result["duration_ms"] == 2220
    assert (workspace / "voice/timeline.json").exists()
    script.script_id = "new"
    write_json(path, script.model_dump(mode="json"))
    blocked = json.loads(call("check-script", path, code=1))
    assert not blocked["passed"] and blocked["closest"]["script_id"] == "rf_video_01"
    call("tts", path, "--out", workspace / "blocked", code=1)
    assert not (workspace / "blocked").exists()


def test_dispatch_and_score(workspace, metric, manifest):
    (workspace / "final.mp4").write_bytes(b"local-media")
    path = workspace / "input.json"
    write_json(path, manifest.model_dump(mode="json"))
    assert manifest.video_id in json.loads(call("package", path))["package"]
    write_json(path, [metric.model_dump(mode="json")])
    assert json.loads(call("score-48h", path, "--no-save"))[0]["decision"] == "small_boost_top"
    assert not (workspace / "data/metrics/batch_01.json").exists()
    call("score-48h", path)
    assert json.loads(call("validate"))["batches"] == 1
