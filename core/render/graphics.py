"""SVG optics primitives. Illustrative geometry and diffraction limits, never a lens prescription."""

import math
from html import escape

from core.models import Metric, Shot

# Front/rear vertex, signed radii, index, clear semi-diameter. Drawing units.
LENSES = (
    (130, 206, 350, -450, 1.61, 152),
    (260, 300, -550, 460, 1.62, 128),
    (410, 483, 530, -640, 1.55, 116),
    (539, 573, -600, -400, 1.61, 100),
)


def trace(height: float, angle: float) -> tuple[list[tuple[float, float]], float]:
    """Intersect each spherical interface and refract relative to its local normal."""
    x, y, n = 0.0, height, 1.0
    points = [(x, y)]
    for a, b, r, s, glass, aperture in LENSES:
        for vertex, radius, out in ((a, r, glass), (b, s, 1.0)):
            center = vertex + radius
            projection = (center - x) * math.cos(angle) - y * math.sin(angle)
            disc = projection**2 - ((x - center) ** 2 + y**2 - radius**2)
            travel = projection - math.copysign(math.sqrt(disc), radius)
            x += travel * math.cos(angle)
            y += travel * math.sin(angle)
            if travel < 0 or abs(y) > aperture:
                raise ValueError("光线越过了示意镜片的有效口径")
            normal = -math.asin(y / radius)
            angle = normal + math.asin(n / out * math.sin(angle - normal))
            n = out
            points.append((x, y))
    return points, math.tan(angle)


def svg(body: str) -> str:
    return f'<svg viewBox="0 0 900 510" width="100%" height="100%" aria-hidden="true">{body}</svg>'


def text(x, y, label, size=25, anchor="start", color="currentColor"):
    return (
        f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{max(32, size)}" '
        f'fill="{color}">{escape(str(label))}</text>'
    )


def ray_diagram(key: str) -> str:
    rays = []
    points, slope = trace(0.01, 0)
    x, y = points[-1]
    focus = x - y / slope
    body = f"""<defs><linearGradient id="lens{key}" x2="1" y2=".3">
      <stop stop-color="var(--accent)" stop-opacity=".64"/>
      <stop offset=".18" stop-color="var(--accent)" stop-opacity=".14"/>
      <stop offset=".64" stop-color="var(--accent)" stop-opacity=".025"/>
      <stop offset=".98" stop-color="var(--accent)" stop-opacity=".43"/>
      </linearGradient></defs>
      <g transform="translate(45 254)">
      <path d="M0 0 H808" stroke="currentColor" opacity=".6" stroke-dasharray="10 9"/>
      <path class="pulse" d="M350 -165V-85h-10m10 170h-10m10 0v80"
        stroke="var(--warn)" fill="none" stroke-width="6"/>
      <path class="pulse" d="M{focus:.2f} -156v312" stroke="var(--accent)" stroke-width="3"/>
    """
    for a, b, r, s, _, h in LENSES:
        left = a + r - math.copysign(math.sqrt(r * r - h * h), r)
        right = b + s - math.copysign(math.sqrt(s * s - h * h), s)
        body += (
            f'<path d="M{left:.2f} {-h} A{abs(r)} {abs(r)} 0 0 {int(r < 0)} {left:.2f} {h}'
            f' H{right:.2f} A{abs(s)} {abs(s)} 0 0 {int(s < 0)} {right:.2f} {-h} Z" '
            f'fill="url(#lens{key})" stroke="var(--accent)" stroke-width="2.4"/>'
        )
    for field, color, heights in [
        (0.0, "var(--accent)", range(-110, 111, 22)),
        (0.11, "var(--secondary)", range(-132, 45, 22)),
    ]:
        for height in heights:
            points, slope = trace(height, field)
            x, y = points[-1]
            points.append((focus, y + (focus - x) * slope))
            d = "M" + " L".join(f"{x:.2f} {y:.2f}" for x, y in points)
            rays.append(
                f'<path class="draw" d="{d}" pathLength="1" stroke="{color}" '
                'fill="none" stroke-width="2.1" opacity=".9"/>'
            )
            if height in (-110, 110, -132, 44):
                rays.append(
                    f'<path class="wave" d="{d}" pathLength="1" stroke="{color}" '
                    'stroke-dasharray=".055 .945" fill="none" stroke-width="4"/>'
                )
    body += "".join(rays)
    body += f'<circle class="pulse" cx="{focus:.2f}" r="8" fill="var(--accent)"/></g>'
    body += text(395, 62, "光阑", 25, "middle", "var(--warn)")
    body += text(round(focus) + 45, 62, "近轴焦面", 24, "middle")
    body += text(52, 464, "●  轴上", 26, color="var(--accent)")
    body += text(208, 464, "●  离轴", 26, color="var(--secondary)")
    body += text(850, 464, f"{len(LENSES)} 片球面光路模型", 23, "end")
    return svg(body)


def vignetting_diagram(key: str) -> str:
    """Same tilted bundle and stop, two front clear apertures. Qualitative field shading."""
    body = text(54, 48, "斜入射光束") + text(720, 48, "四角亮度示意", anchor="middle")
    for i, (label, aperture, shade) in enumerate([("前组偏小", 39, 0.92), ("留出余量", 80, 0.18)]):
        y = 158 + i * 219
        gradient = f"corner{key}-{i}"
        body += f"""
          <defs><radialGradient id="{gradient}" r="70%">
            <stop offset=".35" stop-color="#fae9b8"/>
            <stop offset="1" stop-color="#fae9b8" stop-opacity="{1 - shade}"/>
          </radialGradient></defs>
          <rect x="586" y="{y - 85}" width="268" height="170" rx="5" fill="url(#{gradient})"/>
          <g transform="translate(0 {y})" fill="none">
            <path d="M40 0H540" stroke="currentColor" opacity=".55" stroke-dasharray="8 7"/>
            <path d="M270 -98V{-aperture} M270 {aperture}V98 M505 -90V-42 M505 42V90"
              stroke="currentColor" stroke-width="8"/>
            <path d="M270 {-aperture} Q226 0 270 {aperture} Q314 0 270 {-aperture}Z"
              stroke="var(--accent)" fill="var(--hair)" stroke-width="2"/>
        """
        for h in range(-40, 41, 10):
            # Trace back from the stop through a thin positive lens. At the stop
            # h = front * (1 - distance / focal_length) + distance * incident_slope.
            front = (h - 20) / 0.8
            clipped = abs(front) > aperture
            color = "var(--warn)" if clipped else "var(--accent)"
            path = f"M50 {front - 220 * 20 / 235:.2f}L270 {front}" + (
                "" if clipped else f"L505 {h}"
            )
            body += (
                f'<path class="draw" d="{path}" pathLength="1" stroke="{color}" stroke-width="3"/>'
            )
            if clipped:
                body += f'<circle class="pulse" cx="270" cy="{front}" r="5" fill="{color}"/>'
        body += "</g>" + text(52, y + 75, label)
    return svg(body)


def diffraction_mtf(freq: float, wavelength_nm: int, f_number: float) -> float:
    """Incoherent diffraction-limited circular aperture, object at infinity."""
    u = min(1.0, max(0.0, freq * wavelength_nm * 1e-6 * f_number))
    return 2 / math.pi * (math.acos(u) - u * math.sqrt(1 - u * u))


def chart(f_number: float) -> str:
    xmax = 1e6 / (550 * f_number)
    body = text(52, 41, f"理想圆孔 MTF   /   F{f_number:g}", 27)
    body += text(852, 41, "非相干衍射极限", 24, "end", "var(--warn)")
    for i in range(5):
        x, y = 96 + 184 * i, 81 + 75 * i
        body += (
            f'<path d="M96 {y}H832 M{x} 81V381" '
            'stroke="currentColor" stroke-opacity=".25" stroke-width="1.5"/>'
        )
        body += text(79, y + 8, f"{1 - i / 4:g}", 22, "end")
        body += text(x, 415, round(xmax * i / 4), 22, "middle")
    body += text(852, 478, "空间频率  lp/mm", 22, "end")
    for i, (nm, color) in enumerate(
        [(450, "var(--secondary)"), (550, "var(--accent)"), (650, "var(--warn)")]
    ):
        d = "M" + " L".join(
            f"{96 + 736 * j / 100:.2f} {381 - 300 * diffraction_mtf(xmax * j / 100, nm, f_number):.2f}"
            for j in range(101)
        )
        body += (
            f'<path class="draw" d="{d}" pathLength="1" fill="none" '
            f'stroke-width="4.5" stroke="{color}"/>'
        )
        body += text(48 + 174 * i, 478, f"● {nm} nm", 23, color=color)
    anchor = diffraction_mtf(xmax / 2, 550, f_number)
    y = 381 - 300 * anchor
    body += f"""<g class="reveal"><path d="M464 381V{y}H96" stroke="var(--accent)"
      fill="none" stroke-width="2" stroke-dasharray="6 6"/>
      <circle cx="464" cy="{y}" r="8" fill="var(--accent)"/>
      {text(487, y - 55, f"{anchor:.3f}", 32, color="var(--accent)")}</g>"""
    return svg(body)


def display(metric: Metric) -> str:
    return f"{metric.value:g}" if isinstance(metric.value, float) else metric.value


def diameter_comparison(outer: Metric, inner: Metric) -> str:
    """Two concentric diameter scales with a metrology reticle."""
    r = 185 * float(inner.value) / float(outer.value)
    body = '<g transform="translate(236 253)">'
    for i in range(120):
        length = 18 if i % 10 == 0 else 7
        body += (
            f'<path transform="rotate({i * 3})" d="M0 -216v{length}" '
            'stroke="currentColor" stroke-width="2" opacity=".48"/>'
        )
    body += f"""
        <circle r="185" pathLength="1" class="draw" stroke="var(--accent)"
          fill="var(--hair)" stroke-width="4"/>
        <circle r="{r:.3f}" pathLength="1" class="draw" stroke="var(--warn)"
          fill="var(--background)" stroke-width="5"/>
        <path d="M-218 0H218M0 -218V218" stroke="currentColor"
          stroke-dasharray="10 9" stroke-opacity=".55" stroke-width="1.8"/>
        <circle r="10" class="pulse" fill="none" stroke="var(--accent)" stroke-width="3"/>
        <path class="bar" d="M{-r:.2f} 42H{r:.2f}" stroke="var(--warn)"
          stroke-width="3" pathLength="1" transform="translate(0 -42)"/>
        </g>"""
    for i, m in enumerate([outer, inner]):
        y = 119 + i * 205
        color = "var(--warn)" if i else "var(--accent)"
        body += text(494, y, m.label, 33)
        body += text(494, y + 86, display(m) + " mm", 60, color=color)
        body += (
            f'<path class="bar" d="M494 {y + 116}h{350 * float(m.value) / float(outer.value):.3f}" '
            f'pathLength="1" stroke="{color}" stroke-width="7"/>'
        )
    return svg(body)


def comparison(shot: Shot) -> str:
    if not shot.metrics:
        raise ValueError(f"{shot.segment_id} 的规格对比需要 metrics")
    body = ""
    count = len(shot.metrics)
    if (
        count == 2
        and all(m.unit == "mm" and isinstance(m.value, float) and m.value > 0 for m in shot.metrics)
        and shot.metrics[0].limit == shot.metrics[1].value
        and shot.metrics[1].value <= shot.metrics[0].value
    ):
        return diameter_comparison(*shot.metrics)
    for i, m in enumerate(shot.metrics):
        y = round(249 + (i - (count - 1) / 2) * min(170, 475 / count))
        label = m.label
        value = (display(m) + "  " + m.unit).strip()
        body += text(50, y, label, min(34, 410 // len(label)))
        body += text(850, y, value, min(49, 390 // len(value)), "end", "var(--accent)")
        body += f'<path d="M50 {y + 33}h800" stroke="currentColor" opacity=".18" stroke-width="9"/>'
        if m.full_scale and isinstance(m.value, float):
            width = min(800, max(0, 800 * m.value / m.full_scale))
            body += (
                f'<path class="bar" pathLength="1" d="M50 {y + 33}h{width:.2f}" '
                'stroke="var(--accent)" stroke-width="9"/>'
            )
            if m.limit is not None and 0 <= m.limit <= m.full_scale:
                x = 50 + 800 * m.limit / m.full_scale
                body += (
                    f'<path class="pulse" d="M{x:.2f} {y + 15}v36" '
                    'stroke="var(--warn)" stroke-width="5"/>'
                )
    return svg(body)
