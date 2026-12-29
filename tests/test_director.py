import json

import pytest

from core.quality_gate import language_issues
from core.quality_gate.motion import residual
from core.render.director import Director


@pytest.mark.parametrize("phrase", ["算账", "才算得清", "才算的清", "工程账", "物理账"])
def test_v3_banned(settings, phrase):
    assert "禁用词 " + phrase in language_issues("这里" + phrase, settings.rules, [])


def test_director_word_boundaries(tmp_path):
    path = tmp_path / "timeline.json"
    path.write_text(
        json.dumps(
            {
                "audio_path": "voice.wav",
                "duration_ms": 3000,
                "words": [
                    {"text": str(i), "start_ms": i * 700, "end_ms": i * 700 + 500} for i in range(4)
                ],
            }
        )
    )
    d = Director(path, [0, 2], [0, 1, 3])
    assert d.audio == tmp_path / "voice.wav"
    assert d.at(1.399)[0] == 0
    assert d.at(1.4) == (2, 0, "12")
    assert d.at(3) is None
    with pytest.raises(ValueError):
        Director(path, [0, 2, 1], [0])


def test_zoom_is_not_subject_motion():
    a = bytes(200 if 18 < x < 78 and 18 < y < 78 else 0 for y in range(96) for x in range(96))
    b = bytes(200 if 17 < x < 79 and 17 < y < 79 else 0 for y in range(96) for x in range(96))
    assert residual(a, a) == 0
    assert residual(a, b) < 0.008
    assert residual(a, bytes(9216)) > 0.2
