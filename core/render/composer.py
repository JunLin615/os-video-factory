"""Write self-contained, locally seekable HyperFrames 0.10.52 projects."""

import json
import math
import re
import shutil
from dataclasses import dataclass
from html import escape
from pathlib import Path
from string import Template

from core.assets.base import AssetBundle
from core.config import PlatformProfile, Settings
from core.models import AudioTimeline, ReferenceCard, Shot, VideoScript
from core.render.footage import cover_frame, prepare_video
from core.render.graphics import chart, comparison, display, ray_diagram, vignetting_diagram
from core.render.subtitles import caption_pages
from core.storage import project_root

TEMPLATES = Path(__file__).with_name("templates")


@dataclass(frozen=True)
class Composition:
    project: Path
    cover: Path
    times: list[tuple[int, int]]
    duration: float


def safe_insets(profile: PlatformProfile) -> dict[str, int]:
    vertical = profile.aspect == "9:16"
    m = profile.safe_margin
    pad = 14  # protect even after the configured micro-zoom
    return {
        "t": math.ceil(profile.height * m.top) + pad,
        "r": math.ceil(profile.width * max(m.right, 0.15 if vertical else 0)) + pad,
        "b": math.ceil(profile.height * max(m.bottom, 0.20 if vertical else 0)) + pad,
        "l": math.ceil(profile.width * m.left) + pad,
    }


def _runtime(folder: Path) -> tuple[str, str]:
    modules = project_root() / "node_modules"
    vendor = modules / "hyperframes/dist/vendor/npm/gsap@3.15.0/dist/gsap.min.js"
    gsap = "https://cdn.jsdelivr.net/npm/gsap@3.15.0/dist/gsap.min.js"
    if vendor.is_file():
        shutil.copyfile(vendor, folder / vendor.name)
        gsap = vendor.name
    font = modules / "@fontsource-variable/noto-sans-sc"
    if (font / "index.css").is_file():
        shutil.copytree(font / "files", folder / "files", dirs_exist_ok=True)
        return gsap, (font / "index.css").read_text(encoding="utf-8")
    return gsap, '@font-face{font-family:"Noto Sans SC Variable";src:local("Noto Sans SC")}'


def _hook(script: VideoScript) -> str:
    return (
        script.hook
        or script.segments[0].headline
        or re.split(r"[，。！？]", script.segments[0].narration)[0][:14]
    )


def _cover_title(hook: str) -> str:
    if "\n" in hook:
        return "<br>".join(map(escape, hook.splitlines()))
    if len(hook) <= 6:
        return escape(hook)
    cuts = [i for i in range(1, len(hook))
            if hook[i] not in "，。！？：、"
            and not any(m.start() < i < m.end() for m in re.finditer("为什么", hook))]
    mid = min(cuts, key=lambda i: (hook[i-1] not in "，。！？：、", abs(2*i-len(hook))),
              default=len(hook))
    return escape(hook[:mid]) + "<br>" + escape(hook[mid:])


def _stage(
    shot: Shot, i: int, start: int, end: int, folder: Path, asset: AssetBundle | None, fps: int
) -> str:
    if asset:
        spec = shot.asset
        overlay = ""
        filename = f"media-{i:03d}{asset.path.suffix.lower()}"
        if asset.kind == "video":
            path, timing = prepare_video(
                asset.path, folder / filename, (end - start) / 1000, fps,
                loop=bool(spec and spec.loop), fit=bool(spec and spec.fit_duration),
            )
            media = (
                f'<video id="footage-{i}" class="clip" data-start="{start / 1000:.3f}" '
                f'data-duration="{(end - start) / 1000:.3f}" data-track-index="1" '
                f'src="{path.name}" {timing} muted data-volume="0" '
                'playsinline preload="auto"></video>'
            )
        else:
            shutil.copyfile(asset.path, folder / filename)
            media = f'<img src="{filename}" alt="">'
            if spec and spec.focus_box:
                box = spec.focus_box
                label = f"<b>{escape(spec.focus_label)}</b>" if spec.focus_label else ""
                overlay = (
                    f'<div class="focus-box" data-box="{box.x},{box.y},{box.w},{box.h}">'
                    f"{label}</div>"
                )
        return (
            f'<div class="media" data-fit="{spec.fit_mode if spec else "contain"}">'
            f'<div class="aperture" data-kind="{asset.kind}">'
            f"{media}{overlay}</div></div>"
        )
    if shot.motion == "media_showcase" or shot.visual_type != "hyperframes_motion":
        raise ValueError(f"分镜缺少外部素材 {shot.segment_id}")
    if shot.motion == "metric_chart":
        return chart(shot.f_number)
    if shot.motion == "spec_comparison":
        return comparison(shot)
    if shot.ray_view == "vignetting":
        return vignetting_diagram(str(i))
    return ray_diagram(str(i))


def _metrics(shot: Shot, portrait: bool) -> str:
    cards = []
    for m in (shot.indicators or shot.metrics)[: 2 if portrait else 4]:
        cards.append(
            f'<div class="metric"><small>{escape(m.label)}</small>'
            f"<strong>{escape(display(m))}<i>{escape(m.unit)}</i></strong></div>"
        )
    return '<aside class="metrics">' + "".join(cards) + "</aside>"


def _as_json(data) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")


def _cover_art(script: VideoScript, assets: dict[str, AssetBundle], folder: Path) -> str:
    # The first external shot in editorial order is the lead visual, even after an intro.
    for shot in script.segments:
        if asset := assets.get(shot.segment_id):
            if asset.kind == "video":
                path = folder / "hero.png"
                cover_frame(asset.path, path)
            else:
                path = folder / ("hero" + asset.path.suffix.lower())
                shutil.copyfile(asset.path, path)
            return f'<div class="media"><img src="{path.name}" alt=""></div>'
    return ray_diagram("cover")


def _reference(card: ReferenceCard, start: int) -> str:
    lines = [
        f'<p class="journal">{escape(card.journal)}</p>',
        f'<h2>{escape(card.paper_title)}</h2>',
    ]
    if card.doi:
        lines.append(f'<p class="doi">DOI {escape(card.doi)}</p>')
    if card.tools:
        lines.append(f'<p class="tools">光路建模与可视化：{escape(" · ".join(card.tools))}</p>')
    if card.note:
        lines.append(f'<p class="ref-note">{escape(card.note)}</p>')
    return f'<section id="reference" data-onset="{start}"><div>{"".join(lines)}</div></section>'


def compose(
    script: VideoScript,
    timeline: AudioTimeline,
    settings: Settings,
    directory: Path,
    assets: dict[str, AssetBundle] | None = None,
) -> Composition:
    if script.script_id != timeline.script_id or (
        [s.segment_id for s in script.segments] != [s.segment_id for s in timeline.segments]
    ):
        raise ValueError("音频时间轴与脚本不匹配")
    profile = settings.platforms[script.platform]
    persona = settings.personas[script.persona_id]
    portrait = profile.aspect == "9:16"
    css = persona.css | persona.platform_css.get(script.platform, {})
    if any(re.search(r"[{};<>]", k + v) for k, v in css.items()):
        raise ValueError("非法 CSS 变量")
    css["--font-family"] = css["--font-family"].replace(
        "sans-serif", '"Noto Sans SC Variable","PingFang SC","Noto Sans CJK SC",sans-serif'
    )
    css.update({"--w": f"{profile.width}px", "--h": f"{profile.height}px"})
    css.update({f"--{k}": f"{v}px" for k, v in safe_insets(profile).items()})
    layout = "portrait" if portrait else "landscape"
    theme = persona.platform_theme.get(
        script.platform, "light" if int(css["--background"][1:3], 16) > 160 else "dark"
    )
    if theme == "light":
        layout += " light"
    tokens = "".join(f"{k}:{v};" for k, v in css.items())
    local = [name.strip(' "').strip("'") for name in css["--font-family"].split(",")]
    faces = "".join(
        f'@font-face{{font-family:"{name}";src:local("{name}")}}'
        for name in [*local, "Consolas", "Georgia"]
        if name not in {"Noto Sans SC Variable", "sans-serif", "serif", "monospace"}
    )
    template = Template((TEMPLATES / "index.html").read_text(encoding="utf-8"))
    project, cover = directory / "composition", directory / "cover"
    project.mkdir(parents=True, exist_ok=True)
    cover.mkdir(parents=True, exist_ok=True)
    starts = [s.start_ms for s in timeline.segments]
    starts[0] = 0
    times = list(zip(starts, [*starts[1:], timeline.duration_ms], strict=True))
    total_ms = timeline.duration_ms
    scenes, progress = [], []
    for i, (shot, (start, end)) in enumerate(zip(script.segments, times, strict=True)):
        asset = (assets or {}).get(shot.segment_id)
        art = _stage(shot, i, start, end, project, asset, profile.fps)
        headline = escape(shot.headline or shot.visual_instruction[:16])
        note = escape(shot.annotation or shot.visual_instruction)
        frames = _metrics(shot, portrait)
        extra = "" if shot.metrics or shot.indicators else " no-metrics"
        if asset:
            extra += " showcase"
            note = f'<span>{note}</span>'
            if asset.credit:
                note += f'<b class="credit">{escape(asset.credit)}</b>'
        motion = "media_showcase" if asset else shot.motion or "optical_ray_diagram"
        scenes.append(f"""
        <section class="scene{extra}" id="shot-{i}">
          <div class="heading"><span class="number">{i + 1:02d} / {len(times):02d}</span>
          <h1>{headline}</h1></div>
          <div class="stage {motion}">{art}</div>
          {frames}<div class="note">{note}</div>
        </section>""")
        progress.append(f'<i style="flex:{end - start}"><b></b></i>')
    if card := script.reference_card:
        scenes.append(_reference(card, total_ms))
        total_ms += card.duration_ms
    hook = _hook(script)
    title = _cover_title(hook)
    cover_scene = (
        f'<section class="scene"><div class="heading"><h1>{title}</h1></div>'
        f'<div class="stage{" media_showcase" if assets else ""}">'
        f'{_cover_art(script, assets or {}, cover)}</div>'
        f'<div class="note">{escape(script.cover_note or script.title or persona.role)}</div>'
        "</section>"
    )
    for folder, still in ((project, False), (cover, True)):
        gsap, font = _runtime(folder)
        html = template.substitute(
            width=profile.width,
            height=profile.height,
            fps=profile.fps,
            duration="3.000" if still else f"{total_ms / 1000:.3f}",
            title=escape(script.title or hook),
            tokens=tokens,
            gsap=gsap,
            font=faces + font,
            theme=theme, platform=script.platform,
            skin=escape(css["--card-style"]),
            substyle=escape(css["--subtitle-style"]),
            css=(TEMPLATES / "optics.css").read_text(encoding="utf-8"),
            js=(TEMPLATES / "timeline.js").read_text(encoding="utf-8"),
            layout=layout + (" cover" if still else ""),
            role=escape(persona.role),
            subject=escape(script.subject or script.topic_id),
            scenes=cover_scene if still else "".join(scenes),
            progress="" if still else '<div id="progress">' + "".join(progress) + "</div>",
            captions="" if still else '<div id="captions"></div>',
            pages="[]" if still else _as_json(caption_pages(timeline, portrait)),
            times="[[0,3000]]" if still else _as_json(times),
            cover=_as_json(still),
        )
        (folder / "index.html").write_text(html, encoding="utf-8", newline="\n")
    return Composition(project, cover, times, total_ms / 1000)
