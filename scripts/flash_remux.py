"""Replace only the soundtrack after making the original WAV readable."""

from pathlib import Path

from core.render.director import Director

if __name__ == "__main__":
    root = Path("artifacts/v3_benchmark_flash")
    track = Director(root / "audio/timeline.json", [0], [0])
    alternate = root / "voice.wav"
    track.mux(
        root / "picture.mp4",
        root / "final_v3.mp4",
        alternate if alternate.is_file() else track.audio,
    )
