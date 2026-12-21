import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from core.cli import app
from core.config import Persona
from core.models import VideoScript
from core.render.pipeline import run_pipeline
from core.storage import read_model, write_json

DEMO = Path(__file__).resolve().parents[1] / "data/samples/demo_c0_humanized_douyin.json"
LINES = [
    "哎，好多人买大光圈镜头有个特别容易混的事儿。你看佳能那支RF85 F1.2，前头滤镜口写着82毫米，听着挺大吧？",
    "但其实真正往里进光的有效口径，也就是咱们光学里说的入瞳，全开也就70.8毫米左右，凭空少了11毫米。",
    "为啥呢？因为入瞳根本不是你拿尺子量出来的物理玻璃大小，而是光圈叶片透过前面那几片镜片成像出来的虚像，直接拿焦距85除以光圈1.2就能算出来。",
    "至于前面那块玻璃为啥非得做那么大一圈，说白了，全是给斜着进来的边缘光线留的余量，不然画面四个角直接暗角拉满。",
]


def test_distinct_optional_samples(settings):
    samples = [p.speech_samples for p in settings.personas.values()]
    assert all(2 <= len(group) <= 5 for group in samples)
    assert len({line for group in samples for line in group}) == sum(map(len, samples))
    missing = settings.personas["c0"].model_dump(exclude={"speech_samples"})
    assert Persona.model_validate(missing).speech_samples == []
    for bad in [["单独一句"], ["样本"] * 6, [" ", "另一段"]]:
        with pytest.raises(ValueError):
            Persona.model_validate({**missing, "speech_samples": bad})


def test_humanized_script_archive_and_render(workspace, settings):
    script = read_model(DEMO, VideoScript)
    assert script.persona_id == "c0" and script.platform == "douyin"
    assert settings.platforms[script.platform].aspect == "9:16"
    assert [shot.narration for shot in script.segments] == LINES
    assert [shot.motion for shot in script.segments] == [
        "spec_comparison",
        "optical_ray_diagram",
        "spec_comparison",
        "optical_ray_diagram",
    ]
    runner = CliRunner()
    sample = workspace / "data/samples" / DEMO.name
    write_json(sample, script.model_dump(mode="json"))
    result = runner.invoke(app, ["check-script", str(sample), "--archive"])
    assert result.exit_code == 0 and json.loads(result.stdout)["passed"]
    validation = runner.invoke(app, ["validate"])
    assert validation.exit_code == 0, validation.output
    info = json.loads(validation.stdout)
    assert info["ok"] and info["samples"] == info["scripts"] == 1
    out = workspace / "dry-run"
    report = run_pipeline(sample, out, produce=True, dry_run=True)
    assert 40000 <= report["duration_ms"] <= 90000
    html = (out / "project/composition/index.html").read_text(encoding="utf-8")
    for item in ['<circle r="185"', "4 片球面光路模型", "85 ÷ 1.2 ≈ 70.83 mm", "四角亮度示意"]:
        assert item in html
    script.segments[0].narration = "由此可见，口径不一样。"
    write_json(sample, script.model_dump(mode="json"))
    assert runner.invoke(app, ["validate"]).exit_code == 1
