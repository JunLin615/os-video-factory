"""Offline OS bridge. Run the adapter inside the renderer's own Python environment."""

import json
import os
import shutil
import subprocess
from pathlib import Path

_DEV_ROOT = Path(r"D:\opensci\OS_dev") if os.name == "nt" else Path.home() / "opensci/OS_dev"


def engine(name):
    """Resolve an explicit override, then PATH, then local development checkouts."""
    key = f"OS_{name.upper()}_BIN"
    command = f"os-{name}"
    if override := os.getenv(key):
        path = Path(override).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"{key} points to a missing executable: {path}")
        return path
    if found := shutil.which(command):
        return Path(found)
    binary = f"Scripts/{command}.exe" if os.name == "nt" else f"bin/{command}"
    branches = ("main", "dev", "publish-033") if name == "render" else ("main",)
    candidates = [_DEV_ROOT / command / branch / ".venv" / binary for branch in branches]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(
        f"Cannot find {command} on PATH or in {', '.join(map(str, candidates))}. Set {key}."
    )


def trace(project, out):
    subprocess.run(
        [engine("optics"), "project", "run", project, "--out-dir", out],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    return json.loads((Path(out) / "optical_scene.json").read_bytes())


def mesh(design, folder, name):
    source = folder / (name + ".json")
    source.write_text(json.dumps(design))
    packet = subprocess.check_output([engine("mech"), "observe", source])
    (part,) = json.loads(packet)["instances"]
    return {"vertices": part["vertices_mm"], "triangles": part["triangles"]}


def studio(scene, camera, timeline, out, size=(1080, 1080), spp=12):
    job = {
        "scene": scene,
        "mode": "studio",
        "preset": "precision",
        "device": "cuda",
        "denoise": True,
        "outputs": ["rgb"],
        "size": size,
        "spp": spp,
        "seed": 31,
        "camera": camera,
        "studio_rig": camera,
        "timeline": timeline,
        "out": str(out.resolve()),
        "max_pixels": 50000000,
        "timeout": 600,
        "memory_mb": 4096,
        "vram_mb": 4096,
    }
    request = out.with_suffix(".job.json")
    request.write_text(json.dumps(job))
    result = subprocess.run([engine("render"), request], capture_output=True, check=False)
    if result.returncode:
        raise RuntimeError((result.stdout + result.stderr)[-1500:])
    out.with_suffix(".report.json").write_bytes(result.stdout)
    return [Path(f["out"]) / "rgb.png" for f in json.loads(result.stdout)["frames"]]


def project(cam, p, side=1080):
    """Return integer (x, y) for a square side or a (width, height) viewport.

    os-render Studio's orthographic span is vertical. Both axes use height/span
    pixels per world unit. Keep the legacy overlay origin at (w/2, h/2) for
    the target, with image y increasing downwards.
    """
    import numpy as np

    width, height = side if isinstance(side, tuple) else (side, side)
    eye, target = np.array(cam["eye"], dtype=float), np.array(cam["target"])
    back = eye - target
    back = back / np.linalg.norm(back)
    right = np.cross(cam.get("up", [0, 0, 1]), back)
    right /= np.linalg.norm(right)
    return tuple(
        np.rint(
            np.array([width, height]) / 2
            + np.array([right, -np.cross(back, right)])
            @ (np.array(p) - target)
            * height
            / cam["span"]
        ).astype(int)
    )


def glow(im, lines, points, color=(58, 255, 188)):
    """Composite thin cores and two scales of additive bloom."""
    from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageOps

    mask = Image.new("L", im.size)
    d = ImageDraw.Draw(mask)
    for line, w, a in lines:
        d.line(line, fill=a, width=w)
    for (x, y), r in points:
        d.ellipse((x - r, y - r, x + r, y + r), 255)
    small = mask.resize(tuple(max(1, n // 4) for n in im.size), Image.Resampling.BOX)
    bloom = (
        ImageChops.add(
            small.filter(ImageFilter.GaussianBlur(3)), small.filter(ImageFilter.GaussianBlur(10))
        )
        .point(lambda x: min(255, x * 6))
        .resize(im.size)
    )
    im = ImageChops.add(im, ImageOps.colorize(bloom, "black", color))
    return ImageChops.add(im, ImageOps.colorize(mask, "black", (220, 255, 241)))
