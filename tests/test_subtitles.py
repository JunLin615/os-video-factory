import re

import pytest

from core.models import AudioTimeline, SegmentTiming, WordTiming
from core.render.subtitles import _break_lines, _page_sizes, caption_pages


def words_for(tokens):
    return [
        WordTiming(segment_id="a", text=token, start_ms=37 + 125*i, end_ms=139 + 125*i)
        for i, token in enumerate(tokens)
    ]


@pytest.mark.parametrize("portrait", [True, False])
@pytest.mark.parametrize("term", ["光学", "入瞳", "口径", "镜头", "数字微镜", "数值孔径", "吸光筒", *"面包板 支杆座 调整架 功率计 光高尺 锁紧螺钉 双合透镜 胶合透镜 消光比 发散角 准直光 笼式结构 同轴度 弥散斑 透过率 冕牌 火石 毫弧度 消色差 光阑 球差 光斑".split()])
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


@pytest.mark.parametrize("portrait", [True, False])
@pytest.mark.parametrize("omit_commas", [True, False])
def test_paper_captions_keep_native_timing_and_words(portrait, omit_commas):
    source = (
        "在5乘5乘5.5毫米的三维空间里，光能利用率远不如纯相位器件，"
        "商用数字微镜也就跑到一两万赫兹，纯靠博士生在台面上手拧镜架。"
        "DMD和FLASH光学实验，Nature文章里是31兆赫兹；再读12.6秒和99.9895%。"
    )
    terms = "5乘5乘5.5毫米 三维 利用率 数字微镜 赫兹 台面 光学 DMD FLASH Nature 31兆赫兹 12.6秒 99.9895%".split()
    for offset in range(17):
        text = "看" * offset + source
        words = words_for(re.sub("[，。；]", "", text) if omit_commas else text)
        seg = SegmentTiming(segment_id="a", text=text, start_ms=0, end_ms=words[-1].end_ms)
        timeline = AudioTimeline(
            script_id="a", audio_path="a.wav", duration_ms=seg.end_ms, segments=[seg], words=words,
        )
        pages = caption_pages(timeline, portrait)
        rows = [r for p in pages for r in p["rows"]]
        assert [item for row in rows for item in row] == [
            [w.text, w.start_ms, w.end_ms] for w in words
        ]
        lines = ["".join(t[0] for t in row) for row in rows]
        for term in terms:
            assert sum(line.count(term) for line in lines) == text.count(term), (term, lines)
        for p in pages[1:]:
            lead = "".join(t[0] for t in p["rows"][0])
            assert not re.match(r"^.{0,2}[，。；]", lead), lead


def test_even_row_count_can_break_at_two_natural_pauses():
    rows = [words_for([token]) for token in ("第一段结束。", "中间一句有", "两行字幕，", "最后一句话。")]
    for i, row in enumerate(rows):
        row[0].start_ms += 150 * i
        row[0].end_ms += 150 * i
    assert _page_sizes(rows, {rows[0][0].end_ms, rows[2][0].end_ms}) == [1, 2, 1]
