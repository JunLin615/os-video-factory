"""FLASH portrait edit. All cue offsets refer to the supplied osc2chat word array."""

import json
import math
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

from core.assets.os_studio import glow, project
from core.assets.paper_pdf import highlight, raster
from core.render.director import Director
from scripts.flash_studio import camera, macro, root

pdf = next((root / "paper").glob("*.pdf"))
rose = "#ff739f"
mint = "#87ffe2"
white = "#fff6f6"
dim = "#bea9c8"
cues = {
    0: ("arm", "光，能切换多快？", "空间光调制"),
    27: ("rate", "几百 Hz", "液晶调制器"),
    40: ("mirror", "一面镜，一个开关", "数字微镜阵列  /  DMD"),
    62: ("rate", "1–2 万 Hz", "DMD 整帧刷新"),
    78: ("front", "一篇关于聚焦的论文", "Nature Communications   /   2024"),
    96: ("f1", "二维微镜，三维聚焦", "FLASH 光路"),
    112: ("focus", "焦点可以跳多快？", "三维寻址"),
    129: ("f3", "31 MHz", "局部峰值   /   25–31 MHz"),
    150: ("rate", "超过 1,000 倍", "焦点刷新  vs.  整帧刷新"),
    166: ("mirror", "芯片超频了？", "微镜的开关速度"),
    178: ("load", "整帧加载有上限", "写入下一幅图案"),
    207: ("f1", "FLASH", "线扫描振幅编码"),
    220: ("mirror", "先排好整幅图案", "二维  /  数字微镜阵列"),
    230: ("arm", "让扫描镜摆起来", "一维  /  谐振扫描"),
    245: ("f1", "把光压成一条线", "柱面镜"),
    262: ("arm", "一列接一列", "线光束扫过微镜阵列"),
    285: ("f2", "散射后，重新聚焦", "振幅全息"),
    300: ("f5", "5 × 5 × 5.5 mm", "三维寻址范围"),
    319: ("focus", "焦点在空间里跳动", "三维随机寻址"),
    335: ("f4", "速度之外", "空间与时间的取舍"),
    358: ("loss", "微镜只有开和关", "限制  01     二值振幅"),
    376: ("dump", "关态光去了哪里？", "反射方向改变"),
    395: ("energy", "可用的光变少了", "光能利用率"),
    409: ("matrix", "先标定，再聚焦", "限制  02     传输矩阵"),
    430: ("tissue", "散射介质在变化", "活体组织  /  原理示意"),
    452: ("speckle", "原来的焦点散了", "标定失效  /  原理示意"),
}
subs = [
    0,
    11,
    20,
    27,
    31,
    40,
    51,
    62,
    71,
    78,
    86,
    96,
    100,
    112,
    120,
    129,
    135,
    146,
    154,
    160,
    166,
    173,
    178,
    184,
    196,
    207,
    215,
    220,
    230,
    238,
    245,
    254,
    262,
    272,
    280,
    285,
    292,
    297,
    300,
    309,
    319,
    327,
    335,
    347,
    358,
    366,
    376,
    383,
    395,
    400,
    409,
    420,
    430,
    441,
    452,
    459,
]
director = Director(root / "audio/timeline.json", list(cues), subs)
paths = json.loads((root / "trace/optical_scene.json").read_bytes())["beam_paths"][0]
rng = np.random.default_rng(31)
stars = rng.uniform(-1, 1, (1100, 3))
noise = rng.normal(size=(3, 180, 180)) + 1j * rng.normal(size=(3, 180, 180))
Y, X = np.mgrid[-1:1:192j, -1:1:108j]
bg = Image.fromarray(
    np.uint8(
        np.array([15, 10, 25])
        + np.exp(-((X + 0.6) ** 2 + (Y + 0.4) ** 2) * 1.7)[:, :, None] * [47, 17, 41]
        + np.exp(-((X - 0.9) ** 2 + (Y - 0.2) ** 2) * 2)[:, :, None] * [18, 15, 43]
    )
).resize((1080, 1920))
fonts = Path(os.environ["WINDIR"]) / "Fonts"


@lru_cache(None)
def font(n, latin=False):
    return ImageFont.truetype(str(fonts / ("bahnschrift.ttf" if latin else "msyhbd.ttc")), n)


def label(im, xy, s, n, color=white, anchor="mm", latin=False):
    d = ImageDraw.Draw(im)
    while font(n, latin).getlength(s) > 952:
        n -= 2
    d.text(xy, s, font=font(n, latin), fill=color, anchor=anchor)


@lru_cache(95)
def plate(name, index):
    im = Image.open(root / name / str(index) / "rgb.png").convert("RGB")
    if name != "arm":
        mask = Image.eval(im.convert("L"), lambda n: 255 if abs(n - 112) <= 1 else 0)
        mask.paste(0, (0, 398, 1080, 870))
        im.paste(bg.crop((0, 420, 1080, 1500)), mask=mask)
    return im


def optics(kind, t, u, k):
    if kind == "arm":
        i = round(15 + 15 * math.sin(t * 4.4))
        im = plate("arm", i)
        P = lambda *p: project(camera, p)
        a = math.atan2(30, 33.54) + (i - 15) * 0.012
        normal = np.array(
            [math.cos(a) * math.cos(0.32), math.sin(a) * math.cos(0.32), math.sin(0.32)]
        )
        v = np.array([1, 0, 0]) - 2 * normal[0] * normal
        x = 19 - 30 * v[0] / v[1]
        source, lens, rear, _ = paths["chief_ray"]["points_mm"]
        track = [P(*source), P(*lens), P(*rear), P(19, 0, 0), P(x, -30, -14.7)]
        lines = [(track, 4, 246), ([P(x, -35, -14.7), P(x, -25, -14.7)], 6, 255)]
        for ray in paths["pupil_rays"][::3]:
            lines.append(([P(*q) for q in ray["points_mm"][:3]], 2, 75))
        for y in (-35, -33, -27, -25):
            lines.append(([track[-2], P(x, y, -14.7)], 2, 105))
        s = (t * 1.65) % 1
        start, end = (P(-21, 0, 0), track[-2]) if s < 0.5 else track[-2:]
        pulse = tuple(np.rint(np.array(start) + (np.array(end) - start) * (2 * s % 1)).astype(int))
        return glow(im, lines, [(pulse, 9), (track[-1], 8), (track[-2], 6)])
    i = round(12 - 12 * math.cos(t * 3.5))
    if kind == "dump":
        i = round(24 * min(1, u * 1.65))
    if kind == "energy":
        i = round(12 + 12 * math.sin(4 * t))
    im = plate("loss" if kind in ("dump", "energy") else "mirror", i)
    P = lambda *p: project(macro, p)
    if kind in ("mirror", "load"):
        lines = []
        for j in range(-3, 4):
            for l in range(-2, 3):
                if (j * 3 + l + int(t * 3)) % 5 <= 1 and (kind != "load" or j <= 7 * (t % 1) - 3):
                    lines.append(([P(j * 5 - 1.9, l * 5, 1.3), P(j * 5 + 1.9, l * 5, 1.3)], 8, 195))
        return glow(im, lines, [])
    a = 0.42 * math.cos(math.pi * min(1, max(0, (i - 6) / 10)))
    center = P(0, 0, 1.2)
    # Normal incidence, reflected angle is twice the mechanical tilt.
    end = P(
        -math.tan(a) * min(29, 14.6 + max(0, a + 0.42) * 28),
        0,
        1.2 + min(29, 14.6 + max(0, a + 0.42) * 28),
    )
    if i >= 16:
        end = P(6.5, 0, 15.8)
    if i <= 6:
        end = P(-12.9, 0, 30)
    lines = [([P(0, 0, 30), center, end], 5, 255)]
    pulse = tuple(np.rint(np.array(center) + (np.array(end) - center) * (t * 2.65 % 1)).astype(int))
    return glow(
        im,
        lines,
        [(center, 11), (end, 7), (pulse, 11)],
        (255, 77, 105) if i >= 16 else (60, 255, 202),
    )


figs = {
    "front": (1, (30, 24, 566, 514), (0.745, 0.744, 0.953, 0.774)),
    "f1": (2, (305, 41, 561, 266), (0.05, 0.63, 0.52, 0.97)),
    "f2": (4, (55, 42, 555, 224), (0.70, 0.02, 0.99, 0.96)),
    "f3": (5, (40, 361, 293, 521), (0.07, 0.30, 0.98, 0.90)),
    "f4": (5, (303, 43, 562, 359), (0.02, 0.26, 0.98, 0.63)),
    "f5": (6, (307, 42, 558, 305), (0.02, 0.50, 0.98, 0.99)),
}


@lru_cache(None)
def panel(kind):
    page, box, _ = figs[kind]
    im = raster(pdf, page, box, 2000)
    im.thumbnail((958, 1030))
    return im


def paper(im, kind, u, k):
    pic = panel(kind)
    region = figs[kind][2]
    if k == 245:
        region = (0.04, 0.36, 0.42, 0.59)
    if k == 207:
        region = (0.01, 0.01, 0.5, 0.28)
    if kind == "front":
        pic = highlight(pic, (0.01, 0.17, 0.87, 0.235), u * 3)
        region = (0.34, 0.744, 0.948, 0.775)
    pic = highlight(pic, region, (u - 0.18) * 2.1, kind != "front")
    x, y = (1080 - pic.width) // 2, (747 if kind == "f2" else 932) - pic.height // 2
    im.paste(pic, (x, y))
    if kind == "f2":
        zoom = raster(pdf, 4, (408, 45, 553, 218), 380)
        im.paste(zoom, (350, 1000))
    if kind == "front" and u > 0.48:
        crop = raster(pdf, 1, (390, 382, 555, 412), 880)
        crop = highlight(crop, (0.64, 0.28, 0.86, 0.64), (u - 0.5) * 4)
        im.paste(crop, (100, 1150))
    source = "Article" if kind == "front" else "Fig. " + kind[1]
    label(im, (540, 1500), source + ", Nature Communications (2024)", 32, dim, latin=True)


def volume(t):
    im = bg.crop((0, 420, 1080, 1500))
    d = ImageDraw.Draw(im)
    a = t * 0.55
    C, S = math.cos(a), math.sin(a)
    M = np.array([[C, -S, 0], [S * 0.39, C * 0.39, -0.93]]) * 300

    def P(p):
        return tuple(np.rint(M @ p + 540).astype(int))

    for p in stars:
        x, y = P(p)
        d.point((x, y), "#997297")
    for j in range(3):
        for l in np.linspace(-1, 1, 6):
            for side in [-1, 1]:
                p = np.roll([-1, l, side], j)
                q = np.roll([1, l, side], j)
                d.line(
                    [P(p), P(q)], "#986c96" if abs(l) == 1 else "#50314e", 3 if abs(l) == 1 else 1
                )
    idx = int(t * 3.5)
    spots = [P(stars[idx - j] * 0.9) for j in range(5)]
    for j, (x, y) in enumerate(spots):
        d.ellipse(
            (x - 11, y - 11, x + 11, y + 11), fill=[white, rose, "#b55481", "#803457", "#53253e"][j]
        )
    target = stars[idx] * 0.9
    lines = [([P(target), P(np.where(np.arange(3) == j, -1, target))], 2, 145) for j in range(3)]
    for j in np.linspace(-1, 1, 9):
        lines.append(([(int(540 + j * 430), 0), spots[0]], 2, 90))
    return glow(im, lines, [(spots[0], 19)], (255, 74, 149))


def scatter(t, k, u):
    fade = 0 if k == 409 else min(1, u * 1.6) if k == 430 else 1
    a = t * (0.6 + fade * 2)
    field = noise[0] + fade * (noise[1] * np.cos(a) + noise[2] * np.sin(a))
    y, x = np.mgrid[-1:1:180j, -1:1:180j]
    field += 19 * (1 - fade) * np.exp(-240 * (x * x + y * y))
    intensity = np.abs(field) ** 2 * np.exp(-2 * (x * x + y * y))
    im = ImageOps.colorize(
        Image.fromarray(np.uint8(np.clip(np.log1p(intensity) * 67, 0, 255))),
        "#150e22",
        "#fffdeb",
        "#fa527c",
        midpoint=135,
    ).resize((1080, 1080))
    if k == 409:
        d = ImageDraw.Draw(im)
        for j in range(18):
            for i in range(6):
                h = int(74 + 78 * math.sin(i * 37 + j * 32 + t * 4))
                d.rectangle(
                    (50 + i * 36, 200 + j * 36, 81 + i * 36, 231 + j * 36), (h + 60, 49, h + 75)
                )
        return glow(
            im, [([(270, 200 + j * 36), (540, 540)], 2, 100) for j in range(18)], [((540, 540), 12)]
        )
    if k == 430:
        d = ImageDraw.Draw(im, "RGBA")
        for i, p in enumerate(stars[:30]):
            x, y = (
                int((p[0] * 700 + t * 82) % 1300 - 100),
                int(530 + p[1] * 490 + 50 * math.sin(i + t * 2)),
            )
            d.ellipse((x - 70, y - 38, x + 70, y + 38), (197, 34, 81, 80), (251, 104, 124, 152), 4)
    return im


def rates(im, t, k, u):
    d = ImageDraw.Draw(im)
    count = {27: 1, 62: 2, 150: 3}[k]
    if k == 27:
        for j in range(22):
            for i in range(11):
                x, y = 88 + j * 42, 856 + i * 42
                a = math.sin(t * 5 + j * 0.3 + i * 0.15)
                d.rounded_rectangle(
                    (x, y, x + 36, y + 36),
                    6,
                    (int(124 + 96 * a), int(57 + 40 * a), int(113 + 72 * a)),
                )
                d.line((x + 18 - 13 * a, y + 8, x + 18 + 13 * a, y + 28), white, 3)
    for j, (title, number, width) in enumerate(
        [("液晶", "几百 Hz", 280), ("DMD 整帧", "约 20 kHz", 525), ("FLASH 焦点", "31 MHz", 924)][
            :count
        ]
    ):
        y = 610 + j * 282
        label(im, (80, y), title, 46, dim, "lm")
        label(im, (988, y), number, 62, white, "rm")
        w = int(width * (min(1, u * 2.4) if j == count - 1 else 1))
        for x in range(0, w, 14):
            h = int(42 + 28 * math.sin(x * 0.035 - t * (4 + j * 5)))
            d.line((80 + x, y + 123 - h, 80 + x, y + 123 + h), [rose, "#cfafff", mint][j], 7)
    label(im, (540, 1440), "刷新频率  /  量级示意", 34, dim)


@lru_cache(None)
def feather():
    return Image.fromarray(
        np.uint8(np.clip(np.minimum(np.arange(1080), 1079 - np.arange(1080)) * 2.3, 0, 255))[
            :, None
        ]
    ).resize((1080, 1080))


def frame(t, cover=False):
    im = bg.copy()
    d = ImageDraw.Draw(im)
    if t >= director.duration:
        im.paste(panel("front"), (61, 310))
        label(im, (540, 190), "论文出处", 62)
        for j, s in enumerate(
            [
                "A. Shibukawa et al.   /   Nature Communications 15, 2926 (2024)",
                "DOI  10.1038/s41467-024-47009-w",
                "© The Author(s) 2024   /   CC BY 4.0",
                "creativecommons.org/licenses/by/4.0/",
            ]
        ):
            label(
                im,
                (540, 1320 + j * 83),
                s,
                43 if j == 1 else 32,
                rose if j == 1 else white,
                latin=True,
            )
        label(im, (540, 1680), "原图经裁切与标注", 30, dim)
        return im
    k, u, sub = director.at(t)
    kind, title, detail = cues[k]
    if kind in figs:
        paper(im, kind, u, k)
    elif kind == "rate":
        rates(im, t, k, u)
    else:
        if kind == "focus":
            pic = volume(t)
        elif kind in ("matrix", "tissue", "speckle"):
            pic = scatter(t, k, u)
        else:
            pic = optics(kind, t, u, k)
        if k in (230, 178, 220):
            box = (245, 40, 950, 745) if k == 230 else (165, 210, 915, 960)
            pic = pic.crop(box).resize((1080, 1080))
        im.paste(pic, (0, 410), feather())
        note = {
            "arm": "OS OPTICS   /   OS MECH   /   OS RENDER     ·     光路示意",
            "mirror": "DMD    /    微镜阵列放大示意",
            "load": "图案写入示意",
            "focus": "X     ×     Y     ×     Z      /      焦点位置示意",
            "loss": "开态    /    关态",
            "dump": "关态光    →    吸光筒",
            "energy": "入射光    −    关态光    =    理想可用光",
        }
        if kind in note:
            label(im, (540, 1450), note[kind], 32, dim)
        if kind in ("energy", "dump", "loss"):
            ratio = (
                1 - min(1, u * 1.8) * 0.55
                if kind == "dump"
                else 0.55 - 0.36 * math.sin(4 * t)
                if kind == "energy"
                else 0.5 + math.cos(t * 3.5) * 0.4
            )
            d.rounded_rectangle((135, 1320, 945, 1342), 10, "#51233d")
            d.rounded_rectangle((135, 1320, 135 + 810 * ratio, 1342), 10, mint)
            label(im, (540, 1386), "可用光能示意", 30)
    if cover:
        title, detail = "31 MHz", "三维焦点如何跳变？"
    label(im, (73, 106), "FLASH   /   31 MHz", 37, rose, "lm", True)
    label(im, (1004, 106), "光学论文精读", 31, dim, "rm")
    d.line((75, 156, 1005, 156), "#60415c", 2)
    d.line((75, 156, 75 + 930 * t / director.duration, 156), rose, 4)
    label(im, (540, 270), title, 122 if title == "31 MHz" else 82, white)
    label(im, (540, 380), detail, 44, rose)
    if cover:
        label(im, (540, 1600), "一块微镜阵列", 88)
        label(im, (540, 1730), "每秒聚焦 3100 万次", 79, rose)
    else:
        label(im, (540, 1642), sub.rstrip("，。；"), 66)
    return im


if __name__ == "__main__":
    if "preview" in sys.argv:
        sheet = Image.new("RGB", (6 * 216, 4 * 384))
        for i, t in enumerate(np.arange(1, 96, 4)):
            sheet.paste(frame(float(t)).resize((216, 384)), (i % 6 * 216, i // 6 * 384))
        sheet.save(root / "preview.jpg", quality=91)
    else:
        frame(1.4, True).save(root / "cover_v3.png")
        director.encode(frame, root / "picture.mp4", codec="h264_nvenc")
        director.mux(
            root / "picture.mp4",
            root / "final_v3.mp4",
            root / "voice.wav" if (root / "voice.wav").exists() else None,
        )
