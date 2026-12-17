"""Bake the outfit GLB's rigid bind pose into playroom triangle batches."""
import io
import json
from pathlib import Path
import struct
import numpy as np
from PIL import Image

folder = Path(__file__).resolve().parents[1] / "assets/Rowan"
with (folder / "source/Rowan Expressions Outfit.glb").open("rb") as f:
    f.seek(12)
    size, tag = struct.unpack("<II", f.read(8))
    g = json.loads(f.read(size))
    f.read(8)
    data = f.read()


def acc(i):
    a = g["accessors"][i]
    v = g["bufferViews"][a["bufferView"]]
    assert "byteStride" not in v and "sparse" not in a
    dtype = {5126: "<f4", 5123: "<u2", 5121: "u1", 5125: "<u4"}[a["componentType"]]
    width = dict(SCALAR=1, VEC2=2, VEC3=3, VEC4=4, MAT4=16)[a["type"]]
    start = v.get("byteOffset", 0) + a.get("byteOffset", 0)
    return np.frombuffer(data, dtype, a["count"] * width, start).reshape(-1, width)


skin = g["skins"][0]
names = [g["nodes"][i]["name"] for i in skin["joints"]]
bind = np.linalg.inv(acc(skin["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1))
pivots = dict(zip(names, bind[:, :3, 3]))
parents = {child: i for i, node in enumerate(g["nodes"]) for child in node.get("children", [])}
bodies = ["Pelvis", "Thigh.R", "Shin.R", "Foot.R", "Thigh.L", "Shin.L", "Foot.L",
          "Spine", None, "Chest", None, "Neck", "Head"]
for side in (".R", ".L"):
    bodies.extend(part + side for part in ("Clavicle", "UpperArm", "Forearm", "Hand"))
points = [pivots.get(name) for name in bodies]
for i in (8, 10):
    points[i] = (points[i-1] + points[i+1]) / 2


def driver(j):
    node = skin["joints"][j]
    while g["nodes"][node]["name"] not in bodies:
        node = parents[node]
    return bodies.index(g["nodes"][node]["name"])


batches = [[] for _ in bodies]
report = {}
for mesh in g["meshes"]:
    for p in mesh["primitives"]:
        a = p["attributes"]
        assert p.get("mode", 4) == 4 and p.get("material", 0) == 0
        assert np.allclose(acc(a["WEIGHTS_0"]), [1, 0, 0, 0])
        joints = np.array([driver(j) for j in acc(a["JOINTS_0"])[:, 0]])
        idx = acc(p["indices"]).reshape(-1, 3)
        assert np.all(joints[idx] == joints[idx[:, :1]])
        verts = np.hstack([acc(a[k]) for k in ("POSITION", "NORMAL", "TEXCOORD_0")])
        assert np.isfinite(verts).all()
        report[mesh["name"]] = len(idx)
        for j in np.unique(joints):
            part = verts[idx[joints[idx[:, 0]] == j]].copy()
            part[:, :, :3] -= points[j]
            batches[j].append(part.astype("<f4").tobytes())

view = g["bufferViews"][g["images"][0]["bufferView"]]
start = view.get("byteOffset", 0)
image = Image.open(io.BytesIO(data[start:start+view["byteLength"]])).convert("RGBA")
with (folder / "rowan.kin").open("wb") as out:
    out.write(struct.pack("<4sII", b"KIN1", *image.size))
    out.write(image.tobytes())
    for pivot, batch in zip(points, batches):
        raw = b"".join(batch)
        out.write(struct.pack("<3fI", *pivot, len(raw)//32))
        out.write(raw)
(folder / "triangles.json").write_text(json.dumps(report, indent=2))
print(image.size, len(report), sum(report.values()))
