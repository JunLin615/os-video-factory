"""Build a scale illustration of the scanning arm and a macro mirror array."""

import json
import math
import subprocess
from pathlib import Path

import numpy as np
from os_render.optics import adapt

from core.assets.os_studio import engine, mesh, studio, trace

root = Path("artifacts/v3_benchmark_flash")
camera = {"eye": [-47, -92, 78], "target": [7, -11, -6], "up": [0, 0, 1], "span": 68}
macro = {"eye": [0, -58, 39], "target": [0, 0, 3], "up": [0, 0, 1], "span": 41}


def metal(color, rough=0.26):
    return {"kind": "metal", "color": color, "roughness": rough}


black = metal([0.065, 0.075, 0.115])
steel = metal([0.51, 0.56, 0.65], 0.21)
gold = metal([0.94, 0.48, 0.18])
silver = metal([0.84, 0.91, 1], 0.12)


def pose(a, pos, axis=2):
    M = np.eye(4)
    i, j = (axis + 1) % 3, (axis + 2) % 3
    M[i, i] = M[j, j] = math.cos(a)
    M[i, j], M[j, i] = -math.sin(a), math.sin(a)
    M[:3, 3] = pos
    return {"matrix": M.tolist()}


def cad(name, base, holes):
    features = [dict(id="stock", **base)]
    last = "stock"
    for i, (x, y, r) in enumerate(holes):
        tool = f"tool{i}"
        features.extend(
            [
                {"id": tool, "op": "cylinder", "origin": [x, y, -1], "radius": r, "height": 12},
                {"id": f"cut{i}", "op": "cut", "left": last, "right": tool},
            ]
        )
        last = f"cut{i}"
    return mesh(
        {"schema": "os-mech/design/1", "units": "mm", "features": features, "result": last},
        root,
        name,
    )


def build():
    project = root / "project.json"
    if not project.exists():
        project.write_bytes(subprocess.check_output([engine("optics"), "project", "example"]))
    path = root / "trace/optical_scene.json"
    optical = json.loads(path.read_bytes()) if path.exists() else trace(project, path.parent)
    objects = adapt(optical, rays=False)["objects"]

    def add(name, mat, **kw):
        objects.append(dict(id=name, material=mat, **kw))

    board = cad("board", {"op": "box", "origin": [-6, -6, 0], "size": [12, 12, 4]}, [(0, 0, 1.22)])
    for x in range(-5, 6):
        for y in range(-5, 5):
            add(
                f"bench{x}_{y}",
                metal([0.155, 0.17, 0.225], 0.41),
                translate=[12 * x, 12 * y, -24],
                **board,
            )
    ring = cad(
        "mount", {"op": "cylinder", "origin": [0, 0, 0], "height": 5, "radius": 9}, [(0, 0, 6.25)]
    )
    add("cell", black, **pose(math.pi / 2, [-1.5, 0, 0], 1), **ring)
    for i, x in enumerate([-1.7, 3.5]):
        vertices = np.array(ring["vertices"]) * [0.99, 0.99, 0.05]
        add(
            f"rim{i}",
            gold,
            **pose(math.pi / 2, [x, 0, 0], 1),
            vertices=vertices.tolist(),
            triangles=ring["triangles"],
        )
    for x in [1, 19]:
        for j, (z, r, h, mat) in enumerate(
            [(-18, 6, 4, black), (-14, 3.7, 5, black), (-9, 2, 7, steel), (-12, 3.8, 0.5, gold)]
        ):
            add(f"post{x}_{j}", mat, radius=r, height=h, translate=[x, 0, z])
    add("fork", black, box=[14, 5, 2], translate=[19, 0, -6])
    add("rotor", silver, box=[0.8, 14, 11], translate=[0, 0, 0])
    add("chip", black, box=[32, 16, 4], translate=[19, -30, -18])
    add("carrier", gold, box=[29, 14, 0.7], translate=[19, -30, -15.7])
    add("pixels", steel, box=[26, 12, 0.4], translate=[19, -30, -15])

    def sequence(name, cam, steps):
        if (root / (name + ".list")).exists() and all(
            (root / name / str(i) / "rgb.png").is_file() for i in range(len(steps))
        ):
            return
        paths = studio({"objects": objects}, cam, steps, root / name)
        (root / (name + ".list")).write_text(
            "\n".join(str(p.relative_to(root.resolve())) for p in paths)
        )

    def rotor(i):
        a = math.atan2(30, 33.54) + (i - 15) * 0.012
        M = np.array(pose(a, [19, 0, 0])["matrix"]) @ np.array(pose(-0.32, [0, 0, 0], 1)["matrix"])
        return {"matrix": M.tolist()}

    sequence(
        "arm",
        camera,
        [{"time": i / 30, "camera": camera, "patch": {"rotor": rotor(i)}} for i in range(31)],
    )
    objects.clear()
    add("substrate", black, box=[42, 32, 2], translate=[0, 0, -2])
    add("die", gold, box=[38, 28, 0.5], translate=[0, 0, -0.8])
    frames = []
    for i in range(25):
        patch = {}
        for x in range(-3, 4):
            for y in range(-2, 3):
                key = f"m{x}_{y}"
                if not i:
                    add(key, silver, box=[4.82, 4.82, 0.34])
                    add(
                        "pivot" + key,
                        steel,
                        radius=0.72,
                        height=1.7,
                        translate=[5 * x, 5 * y, 0.22],
                    )
                patch[key] = pose(
                    0.21
                    * math.cos(math.pi * max(0, min(1, (i - 6 - x * 2) / 10)))
                    * (-1 if (x + 2 * y) % 3 == 1 else 1),
                    [5 * x, 5 * y, 1.2],
                    1,
                )
        frames.append({"time": i / 30, "camera": macro, "patch": patch})
    sequence("mirror", macro, frames)
    from os_render.optics import revolve

    for j in range(7):
        a = j * 1.2
        v, f = revolve([(a, 3.2), (a + 1.2, 3.2), (a + 1.2, 4.4), (a + 0.2, 4.4), (a, 4.2)])
        axis = np.array([0.407, 0, 0.914])
        v = (
            v[:, 0, None] * axis
            + v[:, 1, None] * [0, 1, 0]
            + v[:, 2, None] * [-0.914, 0, 0.407]
            + [6.5, 0, 15.8]
        )
        add("dump" + str(j), black if j != 1 else gold, vertices=v.tolist(), triangles=f.tolist())
    add("trap", black, radius=3.8, height=1, translate=[9.5, 0, 22])
    sequence("loss", macro, frames)


if __name__ == "__main__":
    build()
