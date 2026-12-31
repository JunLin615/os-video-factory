import json

import pytest
from typer.testing import CliRunner

from core.cli import app
from core.quality_gate import (
    NarrationMetrics,
    NarrationReport,
    check_narration_batch,
    check_narration_naturalness,
    language_issues,
)


# Self-contained reference and conversational revision of the same lens demonstration.
DOUBLET = (
    "镜筒拆下来擦了一回，怎么装回去以后，这个光斑就再也调不小了呢？"
    "你看啊，里面这片胶合镜，是把一片凸的冕牌玻璃和一片负光焦度的火石玻璃粘在了一起。"
    "咱们先照着这张剖面图，让左边过来的平行光从比较鼓的这一面进去。"
    "你盯着最外边那两条线看，它们跟中间那几条差不多是在同一个地方交叉的。"
    "好，咱们把光关掉，再把整片镜子掉个头。"
    "重新通光以后，你看外圈的光，哎，它还没走到中间那几条光线的焦点，就已经穿过光轴了。"
    "那我把相机往前挪一点，能不能补回来啊？"
    "咱们来回找一找，拿两个方向各自最小的光斑来比，这个例子里，装反了以后，"
    "光斑的均方根半径还是有原来的四倍多。"
    "所以下次你要拆镜筒，先关光，拿手机拍一张装配照，再往筒上贴个小箭头，把哪头接平行光给记下来。"
    "回头照着图一装，就不用再挨个儿试了。"
)
NATURAL = (
    "镜筒拆下来擦了一回，怎么等我把它装回去以后，光斑就再也调不小了呢？"
    "你看啊，镜筒里装的这片胶合镜，其实是把两种不同的玻璃粘在了一起。"
    "咱们照着这张剖面图，让左边过来的平行光从比较鼓的这一面进去。"
    "你盯着最外边那两条线看，它们跟中间那几条差不多是在同一个地方交叉的。"
    "咱们先把光源给关了，再把整片镜子掉个头。"
    "等我把光源重新打开，你再看看外圈的光走到了哪儿。"
    "它还没走到中间那几条光线的焦点，就已经穿过光轴了。"
    "那我把相机往前挪一点，能不能补回来啊？"
    "我来来回回试了好几次，两个方向各自最小的光斑我都拍下来了。"
    "你把这两张照片放在一起看，装反了以后那个光斑还是大了好几圈。"
)


def test_conversational_reference(settings):
    report = check_narration_naturalness(NATURAL, settings.rules)
    assert isinstance(report, NarrationReport) and report.passed, report.issues
    assert isinstance(report.metrics, NarrationMetrics)
    assert report.metrics.chars >= 180
    assert report.to_dict()["metrics"] == report.metrics.to_dict()
    assert not report.step1_checked


def test_reference_doublet_passes_as_conversational(settings):
    report = check_narration_naturalness(DOUBLET, settings.rules)
    assert report.passed, report.issues
    assert report.metrics.bare_short_ratio <= 0.28


def test_short_text_keeps_all_existing_checks(settings):
    text = "综上所述；徒手对光。不是偏了，而是歪了。偏吗？怎么偏？偏多少？"
    banned = ["徒手对光"]
    report = check_narration_naturalness(text, settings.rules, banned)
    assert report.issues == language_issues(text, settings.rules, banned)
    assert len(report.issues) == 4
    assert report.metrics.semicolons == 1


@pytest.mark.parametrize(
    "addition, expected",
    [
        ("镜片位置已经调好了；现在可以把读数记下来了。", "书面分号 1 处"),
        ("功率计的读数已经稳定了;我把它拍下来了。", "书面分号 1 处"),
        ("第一项查螺纹和孔距。第二项查底座占地。第三项查背面漏光。", "清单枚举标记 3 处"),
        ("其一要核对面包板的孔距。其二要看镜架占了多大地方。", "清单枚举标记 2 处"),
        ("一是探头已经饱和了。二是功率计的波长设错了。", "清单枚举标记 2 处"),
        ("先查光斑，中心没偏，再量直径。", "连续 3 个光杆短分句"),
        ("镜" * 96 + "。", "单句 1 个分句、96 字"),
    ],
)
def test_isolated_regressions(settings, addition, expected):
    report = check_narration_naturalness(NATURAL + addition, settings.rules)
    assert len(report.issues) == 1, report.issues
    assert expected in report.issues[0]
    assert addition[:5] in report.issues[0]


def test_run_on_check_reports_each_sentence(settings):
    sentence = (
        "先核对螺纹，测量孔距，标出位置，支杆固定，检查底座，"
        "调整高度，压块锁紧，校准探头，测功率，记录读数"
    )
    report = check_narration_naturalness(NATURAL + sentence + "！\n" + "光" * 96, settings.rules)
    assert report.metrics.max_clauses == report.metrics.max_short_run == 10
    assert report.metrics.max_sentence_chars == 96
    assert any("单句 10 个分句" in i and sentence[:40] in i for i in report.issues)
    assert any("连续 10 个光杆短分句" in i and sentence[:40] in i for i in report.issues)
    assert any("96 字" in i and "光" * 40 in i for i in report.issues)


def test_sentence_and_clause_boundaries(settings):
    text = "光斑,中心！？\n镜架、压块：把底座锁紧:测功率，,记读数？!再量直径。"
    report = check_narration_naturalness(text, settings.rules, min_chars=1)
    assert report.metrics.sentences == 3
    assert report.metrics.clauses == 8
    assert report.metrics.max_short_run == 2
    assert not any("光杆" in issue for issue in report.issues)
    for n in (6, 7):
        report = check_narration_naturalness(NATURAL + "，".join(["装好了"] * n), settings.rules)
        assert report.passed == (n == 6)
    assert check_narration_naturalness(NATURAL + "镜" * 95, settings.rules).passed


def test_average_clause_limit(settings):
    def check(last):
        text = "".join(
            "，".join([f"{n}号镜架已经重新装好了啊"] * count) + "。"
            for n, count in enumerate([4, 4, 4, 4, last])
        )
        return check_narration_naturalness(text, settings.rules)

    at_limit = check(3)
    assert at_limit.metrics.avg_clauses == 3.8 and at_limit.passed
    assert "平均每句 4.000" in check(4).issues[0]


def test_density_and_length_thresholds(settings):
    def check(chars, le=3, particles="啊"):
        prefix = "了" * le + particles
        # Vary sentence starts so the existing repetition check stays independent.
        text = (prefix + "".join(c * 70 for c in "光斑位置变化"))[:chars]
        text = " \n".join(text[i : i + 80] for i in range(0, chars, 80))
        return check_narration_naturalness(text, settings.rules)

    assert check(179, 0, "").passed
    assert check(180, 0, "").issues[0].startswith("「了」每百字 0.000")
    assert "语气词 0 个" in check(180, 0, "").issues[1]
    assert check(250, 2).passed
    assert check(251, 2).issues[0].startswith("「了」每百字 0.797")
    assert check(349).passed
    assert "语气词 1 个" in check(350).issues[0]
    assert check(350, particles="嘛呀").passed


def test_bare_clause_limit(settings):
    for short in (7, 8):
        text = "".join(
            f"{n:02}号镜架固定好。" if n < short else f"{n:02}号探头已经调好了啊。"
            for n in range(25)
        )
        report = check_narration_naturalness(text, settings.rules)
        assert report.metrics.bare_short_ratio == short / 25
        assert report.passed == (short == 7)


def test_short_clause_definitions_are_distinct(settings):
    text = "查光斑，量直径，把镜架固定，查光斑，测光斑中心位置差，重测，调好了。"
    metrics = check_narration_naturalness(text, settings.rules).metrics
    assert metrics.max_short_run == 2
    assert metrics.bare_short_clauses == 5


def test_step1_copy_and_revision(settings):
    bad = NATURAL.replace("，", "；", 1)
    copied = check_narration_naturalness(bad, settings.rules, step1_text=bad)
    assert copied.step1_checked and not copied.step1_passed and not copied.step2_changed
    assert any("原样复制" in i for i in copied.issues)
    revised = check_narration_naturalness(NATURAL, settings.rules, step1_text=bad)
    assert revised.passed and revised.step2_changed and not revised.step1_passed
    clean = check_narration_naturalness(NATURAL, settings.rules, step1_text=NATURAL)
    assert clean.passed and clean.step1_passed and not clean.step2_changed
    for length in (0, 119, 120):
        report = check_narration_naturalness(NATURAL, settings.rules, step1_text=" 字 " * length)
        assert report.passed == report.step1_passed == (length >= 120)


def test_batch_all_pairs_and_strict_limit(settings, tmp_path):
    paths = [tmp_path / f"{n}.txt" for n in range(3)]
    for path, text in zip(paths, [NATURAL, "已确认读数。", NATURAL.replace("镜筒", "镜头")]):
        path.write_text(text, encoding="utf-8")
    report = check_narration_batch(paths, settings)
    assert not report["ok"] and report["passed"] == report["count"] == 3
    (pair,) = report["pair_issues"]
    assert (pair["left"], pair["right"]) == (str(paths[0]), str(paths[2]))
    assert settings.rules.dedup.jaccard < pair["jaccard"] < 1
    settings.rules.dedup.jaccard = pair["jaccard"]
    assert check_narration_batch(paths, settings)["ok"]


def test_dedup_uses_four_grams_even_with_other_archive_settings(settings, tmp_path):
    paths = [tmp_path / "a.txt", tmp_path / "b.txt"]
    paths[0].write_text("光斑中心向左偏。", encoding="utf-8")
    paths[1].write_text("光斑中心向左移！", encoding="utf-8")
    settings.rules.dedup.ngram = 2
    settings.rules.dedup.jaccard = 0.5
    batch = check_narration_batch(paths, settings)
    assert batch["pair_issues"][0]["jaccard"] == 3 / 5


def test_cli_step1_lookup_and_dedup(tmp_path):
    drafts, initial = tmp_path / "final", tmp_path / "initial"
    drafts.mkdir()
    initial.mkdir()
    final = drafts / "lens_step2.txt"
    final.write_text(NATURAL, encoding="utf-8-sig")
    (drafts / "ignore.md").write_text("综上所述", encoding="utf-8")
    runner = CliRunner()

    def run(*args, code=0):
        result = runner.invoke(app, ["check-narration", *map(str, args)])
        assert result.exit_code == code, (result.stdout, result.exception)
        report = json.loads(result.stdout)
        assert report["ok"] == (code == 0)
        return report

    args = [drafts, "--persona", "c5_a", "--step1-dir", initial]
    missing = run(*args, code=1)
    assert missing["failed"] == 1 and "缺少 Step 1" in missing["results"][0]["issues"][0]
    assert run(final, "--step1-dir", drafts, code=1)["failed"] == 1
    (initial / "lens_step1.txt").write_text(NATURAL.replace("，", "；", 1), encoding="utf-8")
    assert run(*args)["results"][0]["step2_changed"]
    other = drafts / "other.txt"
    other.write_text(NATURAL, encoding="utf-8")
    (initial / other.name).write_text(NATURAL, encoding="utf-8")
    duplicate = run(*args, code=1)
    assert duplicate["passed"] == 2 and duplicate["pair_issues"][0]["jaccard"] == 1
    other.write_text("徒手对光", encoding="utf-8")
    assert run(final, other)["passed"] == 2
    assert run(other, "--persona", "c5_a", code=1)["failed"] == 1
    assert run(final, "--persona", "unknown", code=1)["error"]
    other.write_text(NATURAL.replace("，", "；", 1), encoding="utf-8")
    assert run(other, code=1)["failed"] == 1
