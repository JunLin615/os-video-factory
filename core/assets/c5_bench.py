"""IP5 teaching models in mm and RGB evidence panels for the audio-first Director.

Build each assembly once in a shot's scratch folder. Extend scene["objects"] with
the returned list and animate its named matrices in Studio timeline patches.
Positions refer to the tile top, post foot, optic center or dump entrance.
"""

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw, ImageFont

from core.assets import os_studio

# Background, accent, foreground. Kept usable in the standalone Studio interpreter.
PALETTES = {
    "douyin": ("#0D1012", "#5CF29B", "#F7FAF8"),
    "bilibili": ("#0F1A28", "#58B8FF", "#EEF5FF"),
    "weixin_channels": ("#141817", "#E2B05E", "#F5F2EB"),
}


def metal(color=(0.12, 0.14, 0.16), rough=0.26):
    """Studio reflectance as normalized RGB or a hex color."""
    if isinstance(color, str):
        color = [v / 255 for v in ImageColor.getrgb(color)]
    return {"kind": "metal", "color": list(color), "roughness": rough}


def glass(color=(0.90, 0.97, 1.0), ior=1.52, rough=0.01):
    return {"kind": "glass", "color": list(color), "ior": ior, "roughness": rough}


def pose(angle=0, pos=(0, 0, 0), axis=2):
    """Right-handed rotation in radians about local x/y/z (0/1/2), then translation."""
    matrix = np.eye(4)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    matrix[i, i] = matrix[j, j] = math.cos(angle)
    matrix[i, j], matrix[j, i] = -math.sin(angle), math.sin(angle)
    matrix[:3, 3] = pos
    return {"matrix": matrix.tolist()}


def axis_x(pos=(0, 0, 0), roll=0):
    """Map a +Z CAD cylinder to the +X optical axis, with roll in radians."""
    alignment = np.array(pose(math.pi / 2, axis=1)["matrix"])
    return {"matrix": (np.array(pose(roll, pos, 0)["matrix"]) @ alignment).tolist()}


def _style(platform, style):
    bg, accent, _ = PALETTES[platform]
    return {
        "body": metal(bg, 0.32),
        "trim": metal(accent, 0.22),
        "steel": metal((0.48, 0.54, 0.60), 0.21),
        "aluminum": metal((0.78, 0.80, 0.82), 0.38),
        "black": {"kind": "diffuse", "color": [0.008] * 3},
        **(style or {}),
    }


def _part(folder, name, material, transform, stock, *tools):
    features = [dict(id="stock", **stock)]
    result = "stock"
    for i, tool in enumerate(tools):
        features.append(dict(id=f"tool{i}", **tool))
        features.append({"id": f"cut{i}", "op": "cut", "left": result, "right": f"tool{i}"})
        result = f"cut{i}"
    design = {"schema": "os-mech/design/1", "units": "mm", "features": features, "result": result}
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    geometry = os_studio.mesh(design, folder, name)
    return dict(id=name, material=material, **transform, **geometry)


def _box(origin, size):
    return {"op": "box", "origin": origin, "size": size}


def _cylinder(radius, height, z=0):
    return {"op": "cylinder", "origin": [0, 0, z], "radius": radius, "height": height}


def _round(folder, name, mat, transform, radius, length, bore=0, section=False):
    tools = []
    if bore:
        tools.append(_cylinder(bore, length + 2, -1))
    if section:
        r = radius + 1
        tools.append(_box([-r, -r, -1], [2 * r, r, length + 2]))
    return _part(folder, name, mat, transform, _cylinder(radius, length), *tools)


def breadboard_tile(folder, name="tile", pos=(0, 0, 0), *, platform="douyin", style=None):
    """One repeatable 25 mm square with a nominal M6 through hole (threads omitted)."""
    return [
        _part(
            folder,
            name,
            _style(platform, style)["body"],
            pose(pos=pos),
            _box([-12.5, -12.5, -8], [25, 25, 8]),
            _cylinder(3, 10, -9),
        )
    ]


def post_stack(
    folder, name="post", pos=(0, 0, 0), *, height=100, alloy="steel", platform="douyin", style=None
):
    """Post top at height above the board. The clamp bolt is one pitch along +X."""
    if alloy not in ("steel", "aluminum") or height <= 46:
        raise ValueError("expected steel or aluminum and height > 46 mm")
    m = _style(platform, style)
    x, y, z = pos
    parts = [
        _round(folder, f"{name}_{key}", m[finish], pose(pos=(x, y, z + dz)), r, h, bore)
        for key, finish, dz, r, h, bore in (
            ("foot", "body", 0, 17, 4, 0),
            ("socket", "body", 4, 12, 36, 6.4),
            ("shaft", alloy, 4, 6.35, height - 4, 0),
            ("collar", "trim", 40, 10, 6, 6.4),
        )
    ]
    parts.append(
        _part(
            folder,
            f"{name}_clamp",
            m["body"],
            pose(pos=(x + 25, y, z)),
            _box([-12, -6, 0], [22, 12, 9]),
            _cylinder(3.3, 11, -1),
            _box([-13, -7, -1], [6, 14, 5]),
        )
    )
    return parts


def lens_cell(folder, name="cell", pos=(0, 0, 0), *, platform="douyin", style=None):
    """Through barrel and two retaining rings for a nominal 25.4 mm optic."""
    m = _style(platform, style)
    x, y, z = pos
    return [
        _round(folder, f"{name}_{key}", m[finish], axis_x((x + dx, y, z)), r, h, bore)
        for key, finish, dx, r, h, bore in (
            ("barrel", "body", -6, 16, 12, 12.8),
            ("front", "trim", -6, 12.75, 2, 11.5),
            ("rear", "steel", 4, 12.75, 2, 11.5),
        )
    ]


def waveplate_mount(
    folder,
    name="waveplate",
    pos=(0, 0, 0),
    *,
    bond="air",
    section=False,
    roll=0,
    platform="douyin",
    style=None,
):
    """Rotary cell with single, air-spaced or cemented plates. Gap exaggerated for teaching.

    section=True cuts away the local -Y half. Roll rotates the insert and its
    index mark about +X, leaving the housing fixed.
    """
    if bond not in ("air", "cemented", "single"):
        raise ValueError("bond must be air, cemented or single")
    m = _style(platform, style)
    x, y, z = pos
    parts = []

    def layer(key, mat, dx, r, h, bore=0):
        transform = axis_x((x + dx, y, z), 0 if key == "housing" else roll)
        parts.append(_round(folder, f"{name}_{key}", mat, transform, r, h, bore, section))

    layer("housing", m["body"], -5, 22, 10, 17.1)
    layer("rotor", m["steel"], -6, 17, 12, 12.75)
    gap = {"air": 1.5, "cemented": 0.25, "single": 0}[bond]
    half = 2 + gap / 2 if bond != "single" else 1
    layer("plate_a", glass(), -half, 12.7, 2)
    if bond != "single":
        layer("plate_b", glass((0.98, 0.94, 0.86)), gap / 2, 12.7, 2)
        if bond == "cemented":
            layer("cement", glass((1, 0.84, 0.52), 1.48), -gap / 2, 12.7, gap)
        else:
            layer("spacer", m["body"], -gap / 2, 12.7, gap, 11.6)
    layer("front", m["trim"], -half - 1, 12.72, 1, 11.5)
    layer("rear", m["body"], half, 12.72, 1, 11.5)
    parts.append(
        _part(
            folder,
            f"{name}_index",
            m["trim"],
            pose(roll, pos, 0),
            _box([-6.35, 13, -0.55], [0.35, 3.5, 1.1]),
        )
    )
    return parts


def beam_dump(folder, name="dump", pos=(0, 0, 0), *, platform="douyin", style=None):
    """Open at -X, with a dark baffle and opaque absorbing back stop."""
    m = _style(platform, style)
    x, y, z = pos
    return [
        _round(folder, f"{name}_{key}", m[finish], axis_x((x + dx, y, z)), r, h, bore)
        for key, finish, dx, r, h, bore in (
            ("shell", "body", 0, 16, 38, 13),
            ("lip", "trim", 0, 12.95, 1, 10),
            ("baffle", "black", 10, 12.95, 3, 9),
            ("stop", "black", 35, 13, 3, 0),
        )
    ]


@lru_cache(maxsize=96)
def _font(px):
    for face in ("msyh.ttc", "NotoSansCJK-Regular.ttc", "PingFang.ttc", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(face, px)
        except OSError:
            pass
    return ImageFont.load_default(size=px)


class _Panel:
    """Use floating-point geometry on a 3x canvas until final downsampling."""

    def __init__(self, size, platform):
        self.size = size
        self.w, self.h = w, h = (3 * size[0], 3 * size[1])
        self.u = min(w, h)
        bg, accent, self.fg = PALETTES[platform]
        self.ink = ImageColor.getrgb(accent)
        self.image = Image.new("RGB", (w, h), bg)
        self.draw = ImageDraw.Draw(self.image, "RGBA")
        self.grid = (*self.ink, 54)
        self.stroke = max(2, round(self.u * 0.005))

    def text(self, x, y, value, em, width, color=None, anchor="lm"):
        value = str(value)
        px = max(1, round(em * self.u))
        font = _font(px)
        length = font.getlength(value)
        if length > width:
            font = _font(max(1, int(px * width / length)))
        self.draw.text((x, y), value, font=font, fill=color or self.fg, anchor=anchor)

    def dot(self, x, y):
        for r, color in ((0.026, (*self.ink, 72)), (0.013, self.ink), (0.006, self.fg)):
            d = self.u * r
            self.draw.ellipse((x - d, y - d, x + d, y + d), fill=color)

    def finish(self):
        return self.image.resize(self.size, Image.Resampling.LANCZOS)


def spec_card(headers, rows, progress=0, *, key_cell=None, size=(1080, 720), platform="douyin"):
    """Sweep across data rows in order. key_cell is a zero-based (data row, column)."""
    n, cols = len(rows), len(headers)
    if not n or not cols or any(len(row) != cols for row in rows):
        raise ValueError("expected a nonempty rectangular specification table")
    if key_cell is not None and not (0 <= key_cell[0] < n and 0 <= key_cell[1] < cols):
        raise ValueError("key_cell outside data rows")
    p = _Panel(size, platform)
    t = min(1.0, max(0.0, progress))
    left, top = p.w * 0.04, p.h * 0.07
    cw, rh = p.w * 0.92 / cols, p.h * 0.86 / (n + 1)
    for i, row in enumerate([headers, *rows]):
        y = top + i * rh
        if i:
            amount = min(1.0, max(0.0, n * t - i + 1))
            if amount:
                x = left + cols * cw * amount
                p.draw.rectangle((left, y, x, y + rh), fill=(*p.ink, 34))
                p.draw.line((x, y, x, y + rh), fill=p.ink, width=p.stroke)
        else:
            p.draw.rectangle((left, y, left + cols * cw, y + rh), fill=(*p.ink, 22))
        for j, value in enumerate(row):
            x = left + cw * j
            if j:
                p.draw.line((x, y, x, y + rh), fill=p.grid, width=p.stroke // 2)
            p.text(
                x + cw * 0.07,
                y + rh / 2,
                value,
                min(0.063, 0.42 * rh / p.u),
                cw * 0.86,
                p.ink if not i else p.fg,
            )
        p.draw.line(
            (left, y + rh, left + cols * cw, y + rh),
            fill=p.grid if i else p.ink,
            width=p.stroke // 2,
        )
    if key_cell is not None:
        i, j = key_cell
        x, y = left + j * cw, top + (i + 1) * rh
        pulse = (1 - math.cos(4 * math.pi * t)) / 2
        d = min(cw, rh) * (0.03 + 0.03 * pulse)
        p.draw.rectangle(
            (x + d, y + d, x + cw - d, y + rh - d),
            outline=(*p.ink, round(130 + 125 * pulse)),
            width=p.stroke,
        )
    return p.finish()


def polar_ellipse(progress, phase_deg=90, temperature_c=20, *, size=(1080, 720), platform="douyin"):
    """Equal amplitudes Ex=cos(t), Ey=cos(t+phase). One cycle per unit progress.

    Supply instantaneous retardance and temperature from the shot's model.
    The panel does not assume a material's temperature coefficient.
    """
    p = _Panel(size, platform)
    w, h = p.w, p.h
    p.text(w * 0.05, h * 0.105, f"δ  {phase_deg:.2f}°", 0.08, w * 0.44, p.ink)
    p.text(w * 0.95, h * 0.105, f"T  {temperature_c:.1f} °C", 0.064, w * 0.4, anchor="rm")
    p.draw.line((0.05 * w, 0.2 * h, 0.95 * w, 0.2 * h), fill=p.grid, width=p.stroke)
    cx, cy, r = w / 2, h * 0.6, min(w * 0.36, h * 0.30)
    for i in range(-4, 5):
        offset = r * i / 4
        color = (*p.ink, 125) if i == 0 else p.grid
        p.draw.line((cx + offset, cy - r, cx + offset, cy + r), color, p.stroke // 2)
        p.draw.line((cx - r, cy + offset, cx + r, cy + offset), color, p.stroke // 2)
    p.text(cx + 1.10 * r, cy, "Ex", 0.044, w * 0.08)
    p.text(cx, cy - 1.16 * r, "Ey", 0.044, w * 0.08, anchor="mm")
    phase = math.radians(phase_deg)

    def point(t):
        return cx + r * math.cos(t), cy - r * math.cos(t + phase)

    path = [point(math.tau * i / 360) for i in range(361)]
    p.draw.line(path, fill=(*p.ink, 150), width=p.stroke, joint="curve")
    angle = math.tau * progress
    tail = [point(angle - i * math.tau / 360) for i in range(72, -1, -1)]
    p.draw.line(tail, fill=p.ink, width=p.stroke * 2, joint="curve")
    p.draw.line([(cx, cy), tail[-1]], fill=p.fg, width=p.stroke // 2)
    p.dot(*tail[-1])
    return p.finish()


def meter_readout(
    samples, progress, *, unit="mW", duration_s=10, size=(1080, 720), platform="douyin"
):
    """Reveal uniformly spaced power or leakage samples (unit='%' for percentage points).

    The instantaneous display and cursor use the same linear interpolation.
    Keep the time and amplitude ranges fixed across all frames of a shot.
    """
    values = np.asarray(samples, dtype=float)
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or not math.isfinite(duration_s)
        or duration_s <= 0
    ):
        raise ValueError("expected at least two finite samples and a positive duration")
    p = _Panel(size, platform)
    w, h = p.w, p.h
    t = min(1.0, max(0.0, progress))
    index = t * (len(values) - 1)
    i = min(int(index), len(values) - 2)
    reading = values[i] + (values[i + 1] - values[i]) * (index - i)
    p.text(w * 0.05, h * 0.16, f"{reading:.5g} {unit}", 0.16, w * 0.62, p.ink)
    p.text(w * 0.95, h * 0.16, f"{t * duration_s:.2f} s", 0.066, w * 0.26, anchor="rm")
    low, high = values.min(), values.max()
    pad = (high - low) * 0.12 or max(abs(low) * 0.05, 0.01)
    low, high = low - pad, high + pad
    left, right, top, bottom = w * 0.19, w * 0.95, h * 0.33, h * 0.86
    for j in range(5):
        f = j / 4
        y = bottom - f * (bottom - top)
        x = left + f * (right - left)
        p.draw.line((left, y, right, y), p.grid, p.stroke // 2)
        p.draw.line((x, top, x, bottom), p.grid, p.stroke // 2)
        p.text(left - w * 0.02, y, f"{low + f * (high - low):.5g}", 0.042, w * 0.15, anchor="rm")
        p.text(x, h * 0.93, f"{f * duration_s:g}", 0.038, w * 0.09, anchor="mm")

    def point(f, value):
        return left + f * (right - left), bottom - (value - low) / (high - low) * (bottom - top)

    path = [point(j / (len(values) - 1), values[j]) for j in range(i + 1)]
    x, y = point(t, reading)
    p.draw.line((x, top, x, bottom), (*p.ink, 155), p.stroke // 2)
    p.draw.line([*path, (x, y)], p.ink, p.stroke, joint="curve")
    p.dot(x, y)
    return p.finish()
