"""OpenStreetMap streets for a recording2sim scene, in the map (odom) frame through the GPS fit (far_buildings.py
gps-fit / align: GEO/gps_fit.json): each street's centerline with its lanes, one-way and parking tags, the
intersections (a node two or more drivable ways share) and the crossing nodes.

    python osm_roads.py fetch GEO [--radius 350]    # GEO/osm_roads.json (Overpass: highway ways, crossing nodes)

    from osm_roads import Streets
    s = Streets(GEO)
    s.ways        # [{id, name, highway, xy (N x 2 map), lanes, oneway (+1 along xy, -1 against, 0 both), tags}]
    s.junctions   # (N x 2) intersections of drivable ways, map xy
    s.crossings   # [{id, xy, tags}] crossing nodes (highway=crossing, crossing=*)
    s.nearest(xy) # (way, distance m, unit direction along the way there, arc index)
"""

import argparse
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sky"))
from far_buildings import OVERPASS, enu_to_map, load_fit, to_enu  # noqa: E402

DRIVABLE = {"motorway", "trunk", "primary", "secondary", "tertiary", "unclassified", "residential", "living_street",
            "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link"}


def fetch(geo: Path, radius: float) -> None:
    lat, lon = json.loads((geo / "osm_buildings.json").read_text())["center"]
    query = f"""[out:json][timeout:90];
(way["highway"](around:{radius},{lat},{lon});
 node["highway"~"crossing|traffic_signals|stop|give_way"](around:{radius},{lat},{lon});
 node["crossing"](around:{radius},{lat},{lon}););
out body geom;"""
    data = None
    for _ in range(3):  # public mirrors answer 502/504 or an HTML error page under load
        for url in OVERPASS:
            request = urllib.request.Request(url, data=urllib.parse.urlencode({"data": query}).encode(),
                                             headers={"User-Agent": "recording2sim-osm-roads"})
            try:
                with urllib.request.urlopen(request, timeout=150) as response:
                    data = json.loads(response.read())
                break
            except (OSError, ValueError) as error:
                print(f"{url}: {str(error)[:120]}", file=sys.stderr)
        if data:
            break
        time.sleep(10)
    if data is None:
        raise SystemExit("every Overpass mirror failed")
    ways = [{"id": f"w{e['id']}", "tags": e.get("tags", {}), "nodes": e.get("nodes", []),
             "latlon": [[p["lat"], p["lon"]] for p in e["geometry"]]} for e in data["elements"] if e["type"] == "way"]
    nodes = [{"id": f"n{e['id']}", "tags": e.get("tags", {}), "latlon": [e["lat"], e["lon"]]}
             for e in data["elements"] if e["type"] == "node"]
    (geo / "osm_roads.json").write_text(json.dumps({"source": "OpenStreetMap contributors (ODbL), Overpass API",
                                                    "center": [lat, lon], "radius_m": radius, "ways": ways, "nodes": nodes}))
    print(f"{len(ways)} highway ways, {len(nodes)} crossing/signal nodes within {radius} m")


class Streets:
    def __init__(self, geo: Path):
        geo = Path(geo)
        fit, rot, trans = load_fit(geo)
        data = json.loads((geo / "osm_roads.json").read_text())
        to_map = lambda ll: enu_to_map(to_enu(np.asarray(ll)[..., 0], np.asarray(ll)[..., 1], fit["lat0"], fit["lon0"]), rot, trans)
        self.ways, self.paths = [], []
        for w in data["ways"]:
            t = w["tags"]
            xy = to_map(w["latlon"])
            if t.get("highway") not in DRIVABLE:
                if t.get("highway") in ("footway", "cycleway", "path", "pedestrian"):
                    self.paths.append({"id": w["id"], "tags": t, "xy": xy})
                continue
            oneway = {"yes": 1, "true": 1, "1": 1, "-1": -1}.get(t.get("oneway", ""), 0)
            lanes = int(t["lanes"]) if t.get("lanes", "").isdigit() else (1 if oneway else 2)
            self.ways.append({"id": w["id"], "name": t.get("name", w["id"]), "highway": t["highway"], "xy": xy,
                              "lanes": lanes, "oneway": oneway, "tags": t})
        # an intersection: where two differently named drivable ways cross or meet (a way split in two is not one)
        found = []
        for i, a in enumerate(self.ways):
            for b in self.ways[i + 1:]:
                if a["name"] == b["name"]:
                    continue
                for p0, p1 in zip(a["xy"][:-1], a["xy"][1:]):
                    for q0, q1 in zip(b["xy"][:-1], b["xy"][1:]):
                        r, s_ = p1 - p0, q1 - q0
                        den = r[0] * s_[1] - r[1] * s_[0]
                        if abs(den) < 1e-9:
                            continue
                        t_ = ((q0 - p0)[0] * s_[1] - (q0 - p0)[1] * s_[0]) / den
                        u_ = ((q0 - p0)[0] * r[1] - (q0 - p0)[1] * r[0]) / den
                        if -0.02 <= t_ <= 1.02 and -0.02 <= u_ <= 1.02:
                            found.append(p0 + t_ * r)
        merged = []
        for p in found:  # a dual carriageway meets a street twice a few metres apart: one junction
            if not any(np.linalg.norm(p - m) < 12 for m in merged):
                merged.append(p)
        self.junctions = np.array(merged).reshape(-1, 2)
        self.crossings = [{"id": n["id"], "xy": to_map(n["latlon"]), "tags": n["tags"]} for n in data["nodes"]
                          if n["tags"].get("highway") == "crossing" or "crossing" in n["tags"]]
        self.signals = [{"id": n["id"], "xy": to_map(n["latlon"]), "tags": n["tags"]} for n in data["nodes"]
                        if n["tags"].get("highway") in ("traffic_signals", "stop", "give_way")]
        pts, seg_dir, owner = [], [], []
        for k, w in enumerate(self.ways):
            xy = w["xy"]
            for a, b in zip(xy[:-1], xy[1:]):
                n = max(int(np.linalg.norm(b - a) / 1.0), 1)
                d = (b - a) / max(np.linalg.norm(b - a), 1e-9)
                pts.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
                seg_dir.append(np.repeat(d[None], n, 0))
                owner.extend([k] * n)
        self._pts = np.vstack(pts) if pts else np.zeros((0, 2))
        self._dir = np.vstack(seg_dir) if seg_dir else np.zeros((0, 2))
        self._owner = np.array(owner, int)

    def nearest(self, xy):
        """(way, distance m, unit direction along the way's drawing order there) of the street nearest xy."""
        d = np.linalg.norm(self._pts - np.asarray(xy, float)[:2], axis=1)
        k = int(np.argmin(d))
        return self.ways[self._owner[k]], float(d[k]), self._dir[k]

    def nearest_many(self, xy):
        """Per point of xy (N x 2): (index into ways, distance, unit direction)."""
        from scipy.spatial import cKDTree

        d, k = cKDTree(self._pts).query(np.asarray(xy, float)[:, :2])
        return self._owner[k], d, self._dir[k]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("fetch")
    p.add_argument("geo", type=Path)
    p.add_argument("--radius", type=float, default=350.0)
    a = parser.parse_args()
    if a.cmd == "fetch":
        fetch(a.geo, a.radius)


if __name__ == "__main__":
    main()
