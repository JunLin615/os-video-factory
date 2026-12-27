"""Convert word intervals to readable short lines without moving a boundary."""

import re
from collections import defaultdict

from core.audio.edge import split_sentence
from core.models import AudioTimeline, WordTiming

# Domain lexicon for dictionary segmentation. The original WordTiming objects stay intact.
_TERMS = """
微镜阵列 数字微镜阵列 谐振扫描 谐振扫描器 散射介质 空间光调制器 振幅全息 预标定 极高 无线 逐行 微芯片 光伏微芯片
黄斑变性 地图样萎缩 感光细胞 双极细胞 神经节细胞 近红外光 对照组 视网膜 光伏像素 数字变焦
面包板 支杆座 调整架 功率计 光高尺 锁紧螺钉 双合透镜 胶合透镜 消光比 发散角 准直光 笼式结构 同轴度 弥散斑 透过率 冕牌 火石 毫弧度 消色差
光学 入瞳 出瞳 口径 孔径 数值孔径 镜头 镜片 镜组 镜架 镜筒 滤镜 直径 半径 焦距
入瞳口径 入瞳直径 光学系统 光学设计 光学镜头 投影镜头 光学元件 光学玻璃 定焦 变焦
视场 视角 焦点 焦平面 像面 像素 成像 画面 光圈 光阑 光轴 光源 光路 光束 光线
波长 激光 合束 分束 入射 反射 折射 折射率 透镜 反射镜 曲率 曲面 球面 非球面
干涉 衍射 色差 球差 像散 像差 镀膜 光栅 准直 边缘 中心 分辨率 通光量 大光圈
明场 斜照 晶圆 检测 微镜 数字微镜 投影 投影机 吸光筒 翻转 开态 关态 方向
毫米 厘米 微米 纳米 单位 参数 设计 系统 结构 位置 距离 比例 对比 测量 计算
可以 需要 看到 看看 这个 那个 一个 一组 同一 因为 所以 为什么 多少 这些
其实 如果 但是 时候 只能 还是 已经 这里 这样 就是 没有 不同 通过 改变
赫兹 兆赫兹 千赫兹 吉赫兹 三维 二维 一维 利用率 光能利用率 台面 台面上 空间 空间里 实验台
博士生 手拧 纯相位 相位 器件 一两万 商用 远不如 纯靠 刷新率 刷新 硬件 芯片
硬镜 真空腔 相干性 相干时间 保住 光镊 位点 铯原子 原子 量级 论文 里面
谐振 扫描器 柱面镜 扫描 聚焦 全息 散射 辅助 振幅 调制 偏振 衍射效率 传输矩阵
开关 频率 能量 效率 标定 实验室 测试 投影仪 镜面 反射光 入射光 光斑 波前
物镜 样品 调整 误差 角度 结果 速度 直接 他们 我们 发现 以前 大概 起来
这个位置 主要 比较 这篇 这套 怎么 还有 一起 左右 放进 看见 跑到
""".split()
_LEXICON = frozenset(_TERMS)
_MAX_TERM = max(map(len, _LEXICON))
_NUMBER = r"\d+(?:[.．]\d+)?"
_UNIT = (
    r"(?:吉赫兹|兆赫兹|千赫兹|赫兹|毫米|厘米|微米|纳米|公里|米|毫秒|微秒|纳秒|秒|分钟|"
    r"小时|毫瓦|瓦|度|倍|帧|[千百十万亿]+|[%％°]|[GMk]?Hz|[munμµ]?m|[munμµ]?s)"
)
_PROTECTED = re.compile(
    rf"{_NUMBER}(?:[乘×xX*]{_NUMBER})*{_UNIT}?|"
    rf"[零一二两三四五六七八九十百千万亿]+{_UNIT}|"
    r"[A-Za-z]+(?:[-/]*\d+(?:\.\d+)?[A-Za-z]*)*",
    re.IGNORECASE,
)
_CLOSE = "，。！？、；：”）》,.!?;:%％"


def _segment(text: str) -> set[int]:
    """Minimum-cost dictionary path, preferring complete terms over isolated Hanzi."""
    n = len(text)
    cost = [0] * (n + 1)
    next_pos = [0] * n
    for i in reversed(range(n)):
        cost[i], next_pos[i] = 3 + cost[i + 1], i + 1
        for j in range(i + 2, min(n, i + _MAX_TERM) + 1):
            if text[i:j] in _LEXICON and 1 + cost[j] < cost[i]:
                cost[i], next_pos[i] = 1 + cost[j], j
    boundaries = {0}
    i = 0
    while i < n:
        i = next_pos[i]
        boundaries.add(i)
    for match in _PROTECTED.finditer(text):
        boundaries.difference_update(range(match.start() + 1, match.end()))
    return boundaries


def _blocks(words: list[WordTiming], pauses: set[int]) -> list[list[WordTiming]]:
    # Intersect linguistic and provider boundaries. A native token spanning two
    # dictionary words cannot be cut without inventing a time inside that token.
    text = "".join(w.text + (" " if w.end_ms in pauses else "") for w in words)
    boundaries = _segment(text)
    blocks: list[list[WordTiming]] = []
    pos = 0
    for word in words:
        if not blocks or (pos in boundaries and word.text[0] not in _CLOSE):
            blocks.append([])
        blocks[-1].append(word)
        pos += len(word.text) + int(word.end_ms in pauses)
    return blocks


def _pause_ends(words: list[WordTiming], source: str) -> set[int]:
    """Edge often omits punctuation, while estimated words retain it."""
    punctuation = re.compile(r"[。！？；，、：,.;!?]")
    pauses = set()
    cursor = 0
    for i, w in enumerate(words):
        pos = source.find(w.text, cursor)
        gap = source[cursor:pos] if pos >= cursor else ""
        if pos >= cursor:
            cursor = pos + len(w.text)
        if i:
            prev = words[i - 1]
            before_dot = prev.text[:-1] or (words[i - 2].text if i > 1 else "")
            decimal = prev.text.endswith(".") and w.text[0].isdigit() and before_dot[-1:].isdigit()
            if not decimal and (punctuation.search(gap) or punctuation.match(prev.text[-1])):
                pauses.add(prev.end_ms)
    return pauses


def _break_lines(words: list[WordTiming], pauses: set[int], budget: int) -> list[list[WordTiming]]:
    """Minimize ragged lines and lonely suffixes. Prefer punctuation and natural pauses."""
    blocks = _blocks(words, pauses)
    n = len(blocks)
    breaks = {n}
    for i in range(1, n):
        end = blocks[i - 1][-1].end_ms
        if end in pauses or blocks[i][0].start_ms - end > 280:
            breaks.add(i)
    costs = [float("inf")] * n + [0.0]
    stops = [0] * n
    for i in reversed(range(n)):
        size = 0
        crossed_pause = False
        for j in range(i + 1, n + 1):
            size += sum(len(w.text) for w in blocks[j - 1])
            crossed_pause |= j > i + 1 and j - 1 in breaks
            if size > budget and j > i + 1:
                break
            score = costs[j] + 2 + ((budget - size) / budget) ** 2 * 5
            if crossed_pause and (j not in breaks or (i and i not in breaks)):
                score += 8
            if j not in breaks:
                score += 6
                if (
                    blocks[j - 1][-1].text[-1] in "的和了把到第与在是从或点"
                    or blocks[j][0].text[0] in "米角片瞳距率"
                ):
                    score += 5
            if size <= 2 and n > 2:
                score += 10
            if i and i not in breaks and j in breaks and size <= 3:
                score += 100  # Don't strand a sentence suffix such as “的。”
            if score < costs[i]:
                costs[i], stops[i] = score, j
    lines = []
    i = 0
    while i < n:
        lines.append([w for block in blocks[i : stops[i]] for w in block])
        i = stops[i]
    return lines


def _page_sizes(lines: list[list[WordTiming]], pauses: set[int]) -> list[int]:
    """Choose one or two rows jointly, including for an even number of lines."""
    n = len(lines)
    costs, counts = [0] * (n + 1), [0] * n
    for i in reversed(range(n)):
        choices = []
        for count in (1, 2):
            j = i + count
            if j > n:
                continue
            penalty = 3
            if j < n:
                left, right = lines[j - 1][-1], lines[j][0]
                if left.end_ms not in pauses and right.start_ms - left.end_ms <= 280:
                    penalty += 5 if left.text[-1] in "的和了把到第与在是从或" else 3
                if left.text[-1] in "。！？；!?;":
                    penalty -= 1
                lead = "".join(w.text for w in lines[j])
                if re.match(r"^.{1,2}[，。！？；、,;!?]", lead):
                    penalty += 100
            choices.append((costs[j] + penalty, -count))
        costs[i], neg = min(choices)
        counts[i] = -neg
    sizes = []
    i = 0
    while i < n:
        sizes.append(counts[i])
        i += counts[i]
    return sizes


def caption_pages(timeline: AudioTimeline, portrait: bool) -> list[dict]:
    by_shot = defaultdict(list)
    for word in timeline.words:
        by_shot[word.segment_id].append(word)
    pages = []
    for segment in timeline.segments:
        words = by_shot[segment.segment_id]
        if not words:
            words = [w for s in segment.sentences or [segment] for w in split_sentence(s)]
        pauses = _pause_ends(words, segment.text)
        lines = _break_lines(words, pauses, 12 if portrait else 17)
        i = 0
        for count in _page_sizes(lines, pauses):
            rows = lines[i : i + count]
            first, last = rows[0][0], rows[-1][-1]
            pages.append(
                {
                    "start": segment.start_ms if i == 0 else first.start_ms,
                    "end": (
                        lines[i + count][0].start_ms
                        if i + count < len(lines)
                        else min(segment.end_ms, last.end_ms + 360)
                    ),
                    "rows": [[[w.text, w.start_ms, w.end_ms] for w in row] for row in rows],
                    "pause_after": [
                        w.end_ms for row in rows for w in row[:-1] if w.end_ms in pauses
                    ],
                }
            )
            i += count
    return pages
