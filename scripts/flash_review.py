"""Decode review sheets from the delivered stream, not the source plates."""

import json
import subprocess

import imageio_ffmpeg
from PIL import Image

from core.quality_gate.motion import audit
from scripts.flash_v3 import cues, director, figs, label, root

video = root / "final_v3.mp4"
ff = imageio_ffmpeg.get_ffmpeg_exe()


def sheet(times, cols, w, h, name, detail=False):
    canvas = Image.new("RGB", (cols * w, len(times) // cols * (h + 42)), "#171022")
    for i, t in enumerate(times):
        vf = ("crop=1080:1080:0:410," if detail else "") + f"scale={w}:{h}"
        raw = subprocess.check_output(
            [
                ff,
                "-v",
                "error",
                "-ss",
                str(t),
                "-i",
                str(video),
                "-vf",
                vf,
                "-frames:v",
                "1",
                "-pix_fmt",
                "rgb24",
                "-f",
                "rawvideo",
                "-",
            ]
        )
        x, y = i % cols * w, i // cols * (h + 42)
        canvas.paste(Image.frombytes("RGB", (w, h), raw), (x, y))
        label(canvas, (x + w // 2, y + h + 20), f"{t:05.2f} s", 23, latin=True)
    canvas.save(root / name, quality=95, subsampling=0)


if __name__ == "__main__":
    sheet([1 + 4 * i for i in range(24)], 6, 270, 480, "storyboard_grid.jpg")
    sheet(
        [49.62, 49.88, 50.1, 50.32, 61.6, 62.07, 62.59, 63.1, 73.67, 74.45, 74.9, 75.92],
        4,
        480,
        480,
        "motion_proof.jpg",
        True,
    )
    results = audit(video, director.cuts, [i for i, v in enumerate(cues.values()) if v[0] in figs])
    for row, (word, (kind, title, _)) in zip(results, cues.items(), strict=True):
        row.update(word=word, kind=kind, title=title)
    (root / "motion.json").write_text(json.dumps(results, ensure_ascii=False, indent=2))
    failed = [r for r in results if not r["passed"]]
    if failed:
        raise ValueError(failed)
