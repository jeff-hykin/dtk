"""A 3D animation of street_builder.py building the low-detail ground: the street network's nodes and axes,
then each segment's strips (road, gutter, curb, sidewalk) swept along it, then the corners and junction patches that
join them, then joints, tree wells and covers, then the layout's leftover fill. It runs the real builder on the live
scene and records every face in the order the builder makes it; nothing is drawn that the builder did not emit.

    PY street_builder_anim.py SIM_LIVE OUT_DIR      -> OUT_DIR/index.html (self-contained; open or publish it)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import street_builder as sb  # noqa: E402

# seconds per stage of the playback
NETWORK_S, SEGMENT_S, JOIN_PIECE_S, DETAIL_S, LOTS_S = 4.0, 2.4, 0.8, 2.0, 3.0
STRIP_ORDER = {"road": 0, "gutter": 1, "curb": 2, "sidewalk": 3, "joints": 4}


def record(sim_live: Path):
    log = []
    face = sb.Sink.face

    def logged(self, group, look, pts, st=None, top=True, collide=False):
        log.append((group, look, np.asarray(pts, float)[:, :3]))
        return face(self, group, look, pts, st, top, collide)

    sb.Sink.face = logged
    try:
        B = sb.Builder(sim_live)
        sink = sb.Sink()
        sb.build(B, sink)
    finally:
        sb.Sink.face = face
    return B, sink, log


def timeline(B, log):
    """Build-order times: start at one junction, grow each street out of it, and drop the next junction in when a
    street reaches it, so the network is laid connected, the way track is laid from a junction outwards."""
    segs = {s["id"]: s for s in B.segs}  # a segment id already names its street, as the face groups do
    seg_order = [s["id"] for s in B.segs]
    nodes = {n["id"]: np.asarray(n["xy"], float) for n in B.nodes}
    node_t, seg_start, seg_from = {}, {}, {}
    first = B.nodes[0]["id"] if B.nodes else None
    frontier = [(NETWORK_S, first)] if first else []
    while frontier:
        frontier.sort(key=lambda e: e[0])
        tn, nid = frontier.pop(0)
        if nid in node_t:
            continue
        node_t[nid] = tn
        for k in seg_order:
            sg = segs[k]
            if k in seg_start or nid not in (sg["n0"], sg["n1"]):
                continue
            # the segment grows out of this junction once its patch is down
            seg_start[k], seg_from[k] = tn + JOIN_PIECE_S, nid
            other = sg["n1"] if sg["n0"] == nid else sg["n0"]
            if other and other not in node_t:
                frontier.append((tn + JOIN_PIECE_S + SEGMENT_S, other))
    # streets that touch no junction, and junctions no street reached, follow in order
    tail = max([v + SEGMENT_S for v in seg_start.values()] + [v + JOIN_PIECE_S for v in node_t.values()] + [NETWORK_S])
    for k in seg_order:
        if k not in seg_start:
            seg_start[k], seg_from[k], tail = tail, None, tail + SEGMENT_S
    for nid in nodes:
        if nid not in node_t:
            node_t[nid], tail = tail, tail + JOIN_PIECE_S
    built_t = max([v + SEGMENT_S for v in seg_start.values()] + [v + JOIN_PIECE_S for v in node_t.values()])
    detail_t0 = built_t
    lots_t0 = detail_t0 + DETAIL_S
    faces = []
    for group, look, pts in log:
        head, _, part = group.partition("/")
        c = pts[:, :2].mean(0)
        if head in segs:
            sg = segs[head]
            st = B.S[sg["street"]]["axis"]
            arc, _, _ = st.project(c)
            lo, hi = sorted((float(sg["s0"]), float(sg["s1"])))
            frac = 0.0 if hi - lo < 1e-6 else float(np.clip((arc[0] - lo) / (hi - lo), 0, 1))
            # swept away from the junction it grows out of
            start_xy = nodes.get(seg_from[head]) if seg_from[head] else None
            if start_xy is not None and abs(st.project(start_xy)[0][0] - hi) < abs(st.project(start_xy)[0][0] - lo):
                frac = 1 - frac
            layer = STRIP_ORDER.get(part, 4)
            t = seg_start[head] + SEGMENT_S * (0.15 * layer / 4 + 0.8 * frac)
            kind, anchor = "strip", None
        elif head.startswith("junction_") or head.startswith("corner_"):
            nid = head.split("_")[1]
            joints = head.endswith("joints")
            t = node_t.get(nid, detail_t0) + (0.6 if joints else (0.0 if head.startswith("junction_") else 0.25))
            kind, anchor = "join", nodes.get(nid, c)
        elif head == "lots":
            t, kind, anchor = lots_t0, "lot", None
        else:
            t, kind, anchor = detail_t0 + DETAIL_S * 0.5, "detail", None
        faces.append({"t": t, "kind": kind, "look": look, "pts": pts, "anchor": anchor})
    axes = []
    for k in seg_order:
        s = segs[k]
        st = B.S[s["street"]]["axis"]
        xy = st.at(np.linspace(float(s["s0"]), float(s["s1"]), 40))
        axes.append({"id": k, "street": s["street"], "xy": xy})
    stages = [
        {"t": 0.0, "label": "Street network: junction nodes and each street's axis from the traffic lanes"},
        {"t": NETWORK_S, "label": "Laying: a junction goes down first, its streets grow out of it, and the next junction drops in where a street reaches it"},
        {"t": built_t, "label": "Every street and junction laid, connected"},
        {"t": detail_t0 + 0.01, "label": "Details: slab joints, tree wells, utility covers"},
        {"t": lots_t0, "label": "Leftover fill from the layout (lots, plazas, under buildings), merged per look"},
    ]
    return faces, axes, nodes, stages, lots_t0 + LOTS_S, seg_start


def write_page(out_dir: Path, B, sink, faces, axes, nodes, stages, total, seg_start):
    allp = np.vstack([f["pts"] for f in faces])
    lo = allp.min(0)
    q3 = lambda p: np.round((np.asarray(p, float) - lo) * 100).astype(int).ravel().tolist()  # cm, 3D
    ground_z = float(np.median(allp[:, 2]))
    with_z = lambda xy: np.c_[np.asarray(xy, float).reshape(-1, 2), np.full(len(np.asarray(xy).reshape(-1, 2)), ground_z + 0.4)]
    data = {
        "extent": q3(allp.max(0)),
        "total": total,
        "stages": stages,
        "nodes": [{"id": k, "xyz": q3(with_z(v))} for k, v in nodes.items()],
        "axes": [{"id": a["id"], "t": seg_start[a["id"]], "xyz": q3(with_z(a["xy"]))} for a in axes],
        "faces": [[round(f["t"], 3), f["kind"], f["look"], q3(f["pts"]), q3(with_z(f["anchor"])) if f["anchor"] is not None else None] for f in faces],
        "stats": {"streets": len(B.S), "nodes": len(B.nodes), "segments": len(B.segs), "triangles": sink.triangles(), "faces": len(faces)},
    }
    template = (Path(__file__).parent / "street_builder_anim.html").read_text()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(template.replace("/*DATA*/null", json.dumps(data, separators=(",", ":"))))
    return out_dir / "index.html"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sim_live", type=Path)
    ap.add_argument("out_dir", type=Path)
    a = ap.parse_args()
    B, sink, log = record(a.sim_live.resolve())
    faces, axes, nodes, stages, total, seg_start = timeline(B, log)
    page = write_page(a.out_dir, B, sink, faces, axes, nodes, stages, total, seg_start)
    print(f"{page}: {len(faces)} faces, {len(B.segs)} segments, {total:.1f} s")


if __name__ == "__main__":
    main()
