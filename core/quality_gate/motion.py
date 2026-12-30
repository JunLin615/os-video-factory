"""Inspect encoded subject pixels, excluding captions, HUD and edits."""

import subprocess
from itertools import pairwise

import imageio_ffmpeg


def residual(a, b, side=96):
    """Fraction of changed interior samples after fitting a slow global zoom/pan."""
    if len(a) != len(b) or len(a) != side * side:
        raise ValueError("expected square grayscale samples")
    mid = side // 2
    sample = range(8, side - 8, 2)
    best = 1.0
    for scale in (1, 0.99, 1.01, 0.98, 1.02, 0.96, 1.04):
        coords = [round((x - mid) * scale) + mid for x in sample]
        for dx, dy in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)):
            changed = 0
            for y, v in zip(sample, coords):
                start = y * side
                base = (v + dy) * side + dx
                changed += sum(abs(a[start + x] - b[base + u]) > 22 for x, u in zip(sample, coords))
                if changed >= best * len(sample) ** 2:
                    break
            best = min(best, changed / len(sample) ** 2)
            if best == 0:
                return 0
    return best


def audit(video, cuts, paper=(), threshold=0.008, hz=4, crop=None):
    """Check each shot, excluding HUD and subtitles unless given a custom FFmpeg crop.

    Evaluate the decoded frame dimensions in the filter itself, including autorotation.
    Portrait and square frames retain the original c2 sampling window.
    """
    if crop is None:
        crop = (
            "crop='if(gt(iw,ih),iw*0.86,iw)':'if(gt(iw,ih),ih*0.66,ih*0.48)':"
            "'if(gt(iw,ih),iw*0.07,0)':'if(gt(iw,ih),ih*0.14,ih*0.24)'"
        )
    elif not crop.startswith("crop="):
        crop = "crop=" + crop
    raw = subprocess.check_output(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-i",
            str(video),
            "-vf",
            f"fps={hz},{crop},scale=96:96",
            "-pix_fmt",
            "gray",
            "-f",
            "rawvideo",
            "-",
        ]
    )
    frames = [raw[i : i + 9216] for i in range(0, len(raw), 9216)]
    if len(frames) < int(cuts[-1] * hz):
        raise ValueError("truncated video")
    results = []
    for i, (a, b) in enumerate(pairwise(cuts)):
        lo, hi = round(a * hz), round(b * hz)
        scores = [residual(frames[j - 1], frames[j]) for j in range(lo + 1, hi)]
        if not scores:
            raise ValueError("cue too short to sample")
        run = longest = 1
        for score in scores:
            run = run + 1 if score < threshold else 1
            longest = max(run, longest)
        results.append(
            {
                "start": a,
                "end": b,
                "active": sum(x >= threshold for x in scores),
                "peak": max(scores),
                "still_seconds": longest / hz,
                "paper": i in paper,
                "passed": i in paper or (max(scores) >= threshold and longest / hz <= 4),
            }
        )
    return results
