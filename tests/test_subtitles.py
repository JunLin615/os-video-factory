import pytest

from core.models import AudioTimeline, SegmentTiming, WordTiming
from core.render.subtitles import _break_lines, _page_sizes, caption_pages


def words_for(tokens):
    return [
        WordTiming(segment_id="a", text=token, start_ms=37 + 125*i, end_ms=139 + 125*i)
        for i, token in enumerate(tokens)
    ]


@pytest.mark.parametrize("portrait", [True, False])
@pytest.mark.parametrize("term", ["光学", "入瞳", "口径", "镜头", "数字微镜", "数值孔径", "吸光筒"])
def test_never_split_terms_or_retime_hanzi(term, portrait):
    budget = 12 if portrait else 17
    for offset in range(budget):
        text = "看" * offset + term * (2 * budget // len(term) + 4) + "啊"
        words = words_for(text)
        segment = SegmentTiming(segment_id="a", text=text, start_ms=0, end_ms=words[-1].end_ms)
        timeline = AudioTimeline(
            script_id="test", audio_path="test.wav", duration_ms=segment.end_ms,
            words=words, segments=[segment],
        )
        pages = caption_pages(timeline, portrait)
        assert len(pages) >= 2
        rows = [row for page in pages for row in page["rows"]]
        assert [item for row in rows for item in row] == [
            [w.text, w.start_ms, w.end_ms] for w in words
        ]
        for row in rows:
            line = "".join(w[0] for w in row)
            assert len(line) <= budget and not line.replace(term, "").strip("看啊")
        for previous, current in zip(pages, pages[1:]):
            assert previous["end"] == current["start"] == current["rows"][0][0][1]


def test_punctuation_and_native_pause_choose_page_boundary():
    rows = [words_for([token]) for token in ("甲", "乙", "丙")]
    for i, row in enumerate(rows):
        row[0].start_ms += 160*i
        row[0].end_ms += 160*i
    assert _page_sizes(rows, {rows[1][0].end_ms}) == [2, 1]
    assert _page_sizes(rows, {rows[0][0].end_ms}) == [1, 2]
    rows[2][0].start_ms += 400
    rows[2][0].end_ms += 400
    assert _page_sizes(rows, set()) == [2, 1]


def test_native_tokens_crossing_a_term_and_gap_avoid_false_matches():
    words = words_for(["光学", "相机", "压色", "差", "入瞳", "口径"])
    lines = _break_lines(words, set(), 6)
    assert all(row[-1].text != "压色" for row in lines)
    words = words_for("第一束光学习成像")
    lines = _break_lines(words, {words[3].end_ms}, 4)
    assert [row[-1].text for row in lines] == ["光", "像"]
