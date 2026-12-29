"""Offline OS bridge. Run the adapter inside the renderer's own Python environment."""

import json
import os
import subprocess
from pathlib import Path


def engine(name):
    path = Path(os.environ[f"OS_{name.upper()}_BIN"])
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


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
    """Project a point using a square Studio orthographic camera."""
    import numpy as np

    eye, target = np.array(cam["eye"]), np.array(cam["target"])
    back = eye - target
    back = back / np.linalg.norm(back)
    right = np.cross([0, 0, 1], back)
    right /= np.linalg.norm(right)
    return tuple(
        np.rint(
            side / 2
            + np.array([right, -np.cross(back, right)])
            @ (np.array(p) - target)
            * side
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
