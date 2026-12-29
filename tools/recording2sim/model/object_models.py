"""Parametric models of street things, built from a few measurements (size from the object's map points, colors from
its photo crops). Each builder returns parts: (trimesh mesh in the object's frame, rgb 0-255, collides) with the
object frame = x forward along its long axis, y left, z up, origin at its footprint center on the ground.
`write_object` turns parts into a USD layer (visual meshes + convex collision hulls) and a .glb.
"""

import json
from pathlib import Path

import numpy as np
import trimesh

from materials import srgb_to_linear

Part = tuple  # (trimesh.Trimesh, rgb, collides)
DARK_GLASS = (28, 32, 40)
TIRE = (22, 22, 24)
CHROME = (150, 150, 155)


def box(lx, ly, lz, at=(0, 0, 0), rgb=(128, 128, 128), collides=True) -> Part:
    m = trimesh.creation.box((lx, ly, lz))
    m.apply_translation(at)
    return (m, rgb, collides)


def cyl(r, h, at=(0, 0, 0), rgb=(128, 128, 128), axis="z", sections=20, collides=True) -> Part:
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    if axis == "y":
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    elif axis == "x":
        m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (0, 1, 0)))
    m.apply_translation(at)
    return (m, rgb, collides)


def extrude_profile(profile_xz, width, y=0.0, rgb=(128, 128, 128), collides=True) -> Part:
    """A side silhouette (x, z polygon) extruded width across y, centered at y."""
    poly = np.asarray(profile_xz, float)
    m = trimesh.creation.extrude_polygon(__import__("shapely.geometry", fromlist=["Polygon"]).Polygon(poly), width)
    # extrude_polygon builds in xy and extrudes along z: turn so the polygon's y is world z and extrusion is world y
    m.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, (1, 0, 0)))
    m.apply_translation((0, width / 2 + y, 0))
    return (m, rgb, collides)


def blob(radii, at, rgb, seed=0, subdivisions=2, roughness=0.12, collides=False) -> Part:
    """A lumpy ellipsoid (tree canopy, shrub)."""
    m = trimesh.creation.icosphere(subdivisions=subdivisions)
    rng = np.random.default_rng(seed)
    m.vertices *= 1 + rng.normal(0, roughness, (len(m.vertices), 1))
    m.vertices *= np.asarray(radii)
    m.apply_translation(at)
    return (m, rgb, collides)


# ---------------------------------------------------------------- vehicles
def car(length, width, height, body_rgb, kind="sedan") -> list[Part]:
    """A car body from its side silhouette: hood, cabin and trunk proportions per kind, glass band, four wheels."""
    L, W, H = length, width, height
    wheel_r = float(np.clip(0.17 * H + 0.06, 0.28, 0.48))
    clearance = wheel_r * 0.55
    belt = clearance + (H - clearance) * (0.55 if kind in ("van", "truck", "suv") else 0.5)
    shapes = {
        # x fractions along the length (rear -> front) of the roof start/end and windscreen/backlight foot
        "sedan": (0.08, 0.30, 0.62, 0.78),
        "hatch": (0.02, 0.10, 0.60, 0.78),
        "suv": (0.02, 0.06, 0.70, 0.80),
        "van": (0.01, 0.03, 0.80, 0.92),
        "pickup": (0.0, 0.0, 0.55, 0.68),
        "truck": (0.0, 0.0, 0.75, 0.82),
    }
    back_foot, roof0, roof1, front_foot = shapes.get(kind, shapes["sedan"])
    x = lambda f: -L / 2 + f * L
    lower = [(x(0), clearance), (x(1), clearance), (x(1), belt - 0.05), (x(0.97), belt), (x(0.03), belt), (x(0), belt - 0.05)]
    parts = [extrude_profile(lower, W, rgb=body_rgb)]
    if kind == "pickup":
        cab = [(x(0.42), belt), (x(front_foot), belt), (x(roof1), H), (x(0.45), H)]
        parts.append(extrude_profile(cab, W * 0.92, rgb=body_rgb))
        parts.append(box(L * 0.4, W * 0.94, 0.08, at=(x(0.2), 0, belt + 0.12), rgb=body_rgb))
        glass = [(x(0.45), belt + 0.08), (x(front_foot) - 0.05, belt + 0.08), (x(roof1) - 0.03, H - 0.06), (x(0.46), H - 0.06)]
    elif kind == "truck":
        cab = [(x(0.74), belt), (x(1), belt), (x(1), H * 0.8), (x(0.76), H * 0.8)]
        parts.append(extrude_profile(cab, W, rgb=body_rgb))
        parts.append(box(L * 0.72, W, H - belt + 0.2, at=(x(0.36), 0, (belt + H) / 2 - 0.1), rgb=(230, 230, 226)))
        glass = [(x(0.78), belt + 0.3), (x(0.99), belt + 0.3), (x(0.99), H * 0.78), (x(0.78), H * 0.78)]
    else:
        top = [(x(back_foot), belt), (x(front_foot), belt), (x(roof1), H), (x(roof0), H)]
        parts.append(extrude_profile(top, W * 0.88, rgb=body_rgb))
        inset = 0.05
        glass = [(x(back_foot) + inset * 2, belt + 0.04), (x(front_foot) - inset * 2, belt + 0.04), (x(roof1) - inset, H - 0.05), (x(roof0) + inset, H - 0.05)]
    # glass skin just proud of the cabin sides
    parts.append(extrude_profile(glass, W * 0.89 + 0.02, rgb=DARK_GLASS, collides=False))
    axle = L / 2 - max(0.65, 0.17 * L)
    for sx in (-axle, axle):
        for sy in (-1, 1):
            parts.append(cyl(wheel_r, 0.22, at=(sx, sy * (W / 2 - 0.1), wheel_r), rgb=TIRE, axis="y"))
    # lamps: rear red, front white
    for sy in (-1, 1):
        parts.append(box(0.04, 0.22, 0.1, at=(-L / 2 - 0.01, sy * (W / 2 - 0.2), belt - 0.15), rgb=(150, 20, 20), collides=False))
        parts.append(box(0.04, 0.22, 0.1, at=(L / 2 + 0.01, sy * (W / 2 - 0.2), belt - 0.15), rgb=(235, 235, 220), collides=False))
    return parts


# ---------------------------------------------------------------- street furniture
def wheelie_bin(length, width, height, rgb) -> list[Part]:
    parts = [box(length * 0.92, width * 0.92, height * 0.9, at=(0, 0, height * 0.45), rgb=rgb)]
    parts.append(box(length, width, height * 0.08, at=(0, 0, height * 0.94), rgb=rgb))
    for sy in (-1, 1):
        parts.append(cyl(0.1, 0.06, at=(-length / 2 + 0.08, sy * width * 0.38, 0.1), rgb=TIRE, axis="y", collides=False))
    return parts


def dumpster(length, width, height, rgb) -> list[Part]:
    parts = [box(length, width * 0.95, height * 0.85, at=(0, 0, height * 0.5), rgb=rgb)]
    parts.append(box(length * 1.02, width, height * 0.06, at=(0, 0, height * 0.95), rgb=tuple(int(c * 0.8) for c in rgb)))
    for sx in (-1, 1):
        for sy in (-1, 1):
            parts.append(cyl(0.07, 0.14, at=(sx * length * 0.4, sy * width * 0.38, 0.07), rgb=TIRE, collides=False))
    return parts


def pole(height, radius, rgb, arm=0.0, head_rgb=(210, 210, 200)) -> list[Part]:
    parts = [cyl(radius, height, at=(0, 0, height / 2), rgb=rgb, sections=12)]
    parts.append(cyl(radius * 1.6, 0.3, at=(0, 0, 0.15), rgb=rgb, sections=12))
    if arm > 0:
        parts.append(box(arm, 0.08, 0.08, at=(arm / 2, 0, height - 0.1), rgb=rgb, collides=False))
        parts.append(box(0.5, 0.25, 0.12, at=(arm, 0, height - 0.2), rgb=head_rgb, collides=False))
    return parts




def bollard(height, radius, rgb) -> list[Part]:
    return [cyl(radius, height, at=(0, 0, height / 2), rgb=rgb, sections=16), blob((radius, radius, radius * 0.5), (0, 0, height), rgb, roughness=0.0)]


def hydrant(height, rgb, cap_rgb) -> list[Part]:
    r = 0.13
    return [
        cyl(r, height * 0.75, at=(0, 0, height * 0.375), rgb=rgb),
        blob((r, r, r * 0.8), (0, 0, height * 0.78), cap_rgb, roughness=0.0),
        cyl(0.05, 0.36, at=(0, 0, height * 0.55), rgb=rgb, axis="y", collides=False),
        cyl(0.18, 0.06, at=(0, 0, 0.03), rgb=rgb),
    ]


def bench(length, width, height, rgb, leg_rgb=(40, 40, 42)) -> list[Part]:
    seat_z = min(0.45, height * 0.6)
    parts = [box(length, width * 0.7, 0.05, at=(0, -width * 0.1, seat_z), rgb=rgb)]
    if height > 0.6:
        parts.append(box(length, 0.05, height - seat_z - 0.1, at=(0, width / 2 - 0.05, (seat_z + height) / 2 + 0.05), rgb=rgb))
    for sx in (-1, 1):
        parts.append(box(0.06, width * 0.8, seat_z, at=(sx * (length / 2 - 0.15), 0, seat_z / 2), rgb=leg_rgb))
    return parts


def lumps(radii, at, rgb, seed=0) -> list[Part]:
    """A planter's plants as one lumpy ellipsoid (the code-built stand-in where no library shrub is given)."""
    return [blob(radii, at, rgb, seed=seed)]


def planter(length, width, height, rgb, plant_rgb=(48, 70, 40), plant_height=0.0, seed=0, plants=lumps) -> list[Part]:
    box_h = height if plant_height <= 0 else max(0.4, height - plant_height)
    parts = [box(length, width, box_h, at=(0, 0, box_h / 2), rgb=rgb)]
    if plant_height > 0:
        parts += plants((length * 0.45, width * 0.45, plant_height * 0.55), (0, 0, box_h + plant_height * 0.45), plant_rgb, seed=seed)
    return parts


def tree(height, canopy_radius, canopy_bottom, trunk_radius, leaf_rgb, trunk_rgb=(70, 55, 42), seed=0) -> list[Part]:
    """Trunk to the canopy, canopy a lumpy ellipsoid spanning canopy_bottom..height."""
    parts = [cyl(trunk_radius, canopy_bottom + 0.4, at=(0, 0, (canopy_bottom + 0.4) / 2), rgb=trunk_rgb, sections=12)]
    half = max(0.3, (height - canopy_bottom) / 2)
    parts.append(blob((canopy_radius, canopy_radius, half), (0, 0, canopy_bottom + half), leaf_rgb, seed=seed, subdivisions=3, roughness=0.15))
    return parts






def a_frame_sign(width, height, rgb) -> list[Part]:
    parts = []
    for s in (-1, 1):
        m = trimesh.creation.box((0.03, width, height))
        m.apply_transform(trimesh.transformations.rotation_matrix(s * 0.2, (0, 1, 0)))
        m.apply_translation((s * height * 0.1, 0, height / 2))
        parts.append((m, rgb, True))
    return parts




def generic_block(length, width, height, rgb) -> list[Part]:
    """Something boxy that is none of the above (electrical cabinet, crate, utility box): a box with a lid line."""
    return [box(length, width, height * 0.96, at=(0, 0, height * 0.48), rgb=rgb), box(length * 1.02, width * 1.02, height * 0.04, at=(0, 0, height * 0.98), rgb=tuple(int(c * 0.85) for c in rgb))]


# ---------------------------------------------------------------- added after looking at the recording's objects
def smart_car(length, width, height, body_rgb, trim_rgb=(25, 25, 28)) -> list[Part]:
    """A two-seat city car: a tall short body, black safety cell around the cabin."""
    wheel_r = 0.27
    parts = [box(length, width, height * 0.45, at=(0, 0, wheel_r * 0.5 + height * 0.225), rgb=body_rgb)]
    cabin = [(-length / 2, height * 0.5), (length / 2 - 0.55, height * 0.5), (length / 2 - 0.9, height), (-length / 2 + 0.1, height)]
    parts.append(extrude_profile(cabin, width * 0.92, rgb=trim_rgb))
    glass = [(-length / 2 + 0.25, height * 0.55), (length / 2 - 0.65, height * 0.55), (length / 2 - 0.95, height - 0.06), (-length / 2 + 0.3, height - 0.06)]
    parts.append(extrude_profile(glass, width * 0.93 + 0.02, rgb=DARK_GLASS, collides=False))
    for sx in (-length / 2 + 0.45, length / 2 - 0.45):
        for sy in (-1, 1):
            parts.append(cyl(wheel_r, 0.2, at=(sx, sy * (width / 2 - 0.1), wheel_r), rgb=TIRE, axis="y"))
    return parts


def bench_variant(length, width, height, rgb, variant="park", seat_rgb=None) -> list[Part]:
    if variant == "slab":
        # folded steel: a seat plate on two slanted plate legs
        seat_z = min(0.45, height)
        parts = [box(length, width, 0.04, at=(0, 0, seat_z - 0.02), rgb=rgb)]
        for sx in (-1, 1):
            leg = trimesh.creation.box((0.04, width * 0.9, seat_z))
            leg.apply_transform(trimesh.transformations.rotation_matrix(sx * 0.35, (0, 1, 0)))
            leg.apply_translation((sx * (length / 2 - 0.25), 0, seat_z / 2))
            parts.append((leg, rgb, True))
        return parts
    if variant == "block":
        return [box(length, width, min(height, 0.5), at=(0, 0, min(height, 0.5) / 2), rgb=rgb)]
    if variant == "concrete_wood":
        h = min(height, 0.48)
        parts = [box(length, width, h - 0.06, at=(0, 0, (h - 0.06) / 2), rgb=rgb)]
        parts.append(box(length * 0.98, width * 0.9, 0.06, at=(0, 0, h - 0.03), rgb=seat_rgb or (165, 135, 95)))
        return parts
    # park: slatted seat and back on cast end frames
    seat_z = 0.45
    parts = []
    for i in range(5):
        parts.append(box(length, 0.07, 0.03, at=(0, -width / 2 + 0.06 + i * (width - 0.12) / 4, seat_z), rgb=rgb, collides=False))
    parts.append(box(length, width * 0.95, 0.02, at=(0, 0, seat_z - 0.02), rgb=rgb))  # one collision plate under the slats
    if height > 0.6:
        for i in range(3):
            parts.append(box(length, 0.03, 0.07, at=(0, width / 2 - 0.03, seat_z + 0.15 + i * 0.12), rgb=rgb, collides=False))
    for sx in (-1, 1):
        parts.append(box(0.06, width, 0.05, at=(sx * (length / 2 - 0.1), 0, 0.03), rgb=rgb))
        parts.append(box(0.06, 0.06, seat_z, at=(sx * (length / 2 - 0.1), -width / 2 + 0.05, seat_z / 2), rgb=rgb))
        parts.append(box(0.06, 0.06, seat_z + 0.4, at=(sx * (length / 2 - 0.1), width / 2 - 0.05, (seat_z + 0.4) / 2), rgb=rgb))
    return parts


def planter_variant(length, width, height, rgb, variant="box", plant_rgb=(48, 70, 40), plant_height=0.5, pot_rgbs=None, seed=0, plants=lumps) -> list[Part]:
    """A planter (a box, a tapered box, a row of round pots) with its plants: plants(radii, center, rgb, seed) -> parts
    fills each one's plant volume (lumps: a code-built ellipsoid; library.shrub_parts: library shrubs)."""
    if variant == "tapered":
        box_h = max(0.5, height - plant_height)
        # a frustum: 8 corners, top wider than the bottom
        lt, wt, lb, wb = length / 2, width / 2, length * 0.4, width * 0.4
        corners = np.array([(-lb, -wb, 0), (lb, -wb, 0), (lb, wb, 0), (-lb, wb, 0), (-lt, -wt, box_h), (lt, -wt, box_h), (lt, wt, box_h), (-lt, wt, box_h)])
        frustum = trimesh.convex.convex_hull(corners)
        parts = [(frustum, rgb, True)]
        parts += plants((length * 0.45, width * 0.5, plant_height * 0.6), (0, 0, box_h + plant_height * 0.4), plant_rgb, seed=seed)
        return parts
    if variant == "round_pots":
        pots = pot_rgbs or [rgb]
        n = len(pots)
        r = min(width / 2, length / (2 * n)) * 0.9
        pot_h = max(0.35, height - plant_height)
        parts = []
        for i, c in enumerate(pots):
            x = -length / 2 + (i + 0.5) * length / n
            pot = trimesh.creation.cylinder(radius=r, height=pot_h, sections=20)
            pot.apply_translation((x, 0, pot_h / 2))
            parts.append((pot, tuple(c), True))
            parts += plants((r * 1.1, r * 1.1, plant_height * 0.6), (x, 0, pot_h + plant_height * 0.4), plant_rgb, seed=seed + i)
        return parts
    return planter(length, width, height, rgb, plant_rgb=plant_rgb, plant_height=plant_height, seed=seed, plants=plants)


def column(height, length, width, rgb, variant="square") -> list[Part]:
    if variant == "round":
        return [cyl(max(length, width) / 2, height, at=(0, 0, height / 2), rgb=rgb)]
    return [box(length, width, height, at=(0, 0, height / 2), rgb=rgb)]


def low_wall(length, width, height, rgb) -> list[Part]:
    return [box(length, max(width, 0.15), height, at=(0, 0, height / 2), rgb=rgb), box(length, max(width, 0.15) + 0.04, 0.05, at=(0, 0, height + 0.025), rgb=tuple(int(c * 0.9) for c in rgb))]


def wall_panel(length, height, rgb, frame_rgb, kind="door", z0=0.0, variant="") -> list[Part]:
    """A door, window or roll-up shutter as a thin panel on a facade (x along the wall, y out of the wall). A door's or
    roll-up's panel collides: its doorway is cut open in the wall (dock.py), so a closed door is what stops a robot
    (13 roll-ups had nothing solid); a window sits on its wall, which collides."""
    parts = [box(length, 0.04, height, at=(0, 0.02, z0 + height / 2), rgb=rgb, collides=kind in ("door", "garage_door"))]
    f = 0.06
    for sx in (-1, 1):
        parts.append(box(f, 0.07, height, at=(sx * (length / 2 - f / 2), 0.035, z0 + height / 2), rgb=frame_rgb, collides=False))
    parts.append(box(length, 0.07, f, at=(0, 0.035, z0 + height - f / 2), rgb=frame_rgb, collides=False))
    if kind == "window":
        parts.append(box(length, 0.1, f, at=(0, 0.05, z0 + f / 2), rgb=frame_rgb, collides=False))
        if variant == "panes":
            n = max(1, int(round(length / 0.9)))
            for i in range(1, n):
                parts.append(box(0.04, 0.06, height, at=(-length / 2 + i * length / n, 0.03, z0 + height / 2), rgb=frame_rgb, collides=False))
            parts.append(box(length, 0.06, 0.04, at=(0, 0.03, z0 + height * 0.55), rgb=frame_rgb, collides=False))
    elif kind == "garage_door":
        n = max(4, int(height / 0.12))
        for i in range(0, n, 2):
            parts.append(box(length - 2 * f, 0.05, 0.02, at=(0, 0.045, z0 + (i + 0.5) * height / n), rgb=tuple(int(c * 0.75) for c in rgb), collides=False))
    return parts


def manhole(diameter, rgb, variant="round", rim_rgb=None) -> list[Part]:
    if variant == "square":
        parts = [box(diameter, diameter, 0.015, at=(0, 0, 0.0075), rgb=rgb, collides=False)]
        if rim_rgb:
            parts.append(box(diameter + 0.16, diameter + 0.16, 0.01, at=(0, 0, 0.005), rgb=rim_rgb, collides=False))
        return parts
    return [cyl(diameter / 2, 0.015, at=(0, 0, 0.0075), rgb=rgb, sections=28, collides=False)]


def stairs(run, width, rise, rgb, rail_rgb, steps=0, landing=0.0, open_tread=False) -> list[Part]:
    """A flight rising along +x: `steps` risers of rise/steps over treads of (run - landing)/steps, then a landing
    `landing` deep at the top; rails on both sides at 0.9 m above the nosings. open_tread: steel dock stairs as the
    photos show them (vf20): thin treads between two sloped stringers, the landing a plate on posts, rails with three
    bars; the robot still walks on solid steps (the stepped blocks stay as collision, not drawn)."""
    n = steps or max(1, int(round(rise / 0.17)))
    length = run
    tread = (run - landing) / n
    parts = []
    for i in range(n):
        h = (i + 1) * rise / n
        depth = tread + (landing if i == n - 1 else 0.0)
        block = box(depth, width, h, at=(-length / 2 + i * tread + depth / 2, 0, h / 2), rgb=rgb)
        parts.append((block[0], rgb, "hull_only") if open_tread else block)
    flight = n * tread
    if open_tread:
        plate, side = 0.04, 0.06
        for i in range(n):
            h = (i + 1) * rise / n
            depth = tread + (landing if i == n - 1 else 0.0)
            parts.append(box(depth - 0.02, width - 2 * side, plate, at=(-length / 2 + i * tread + depth / 2, 0, h - plate / 2), rgb=rgb, collides=False))
        # stringers: a sloped steel plate each side, from the ground at the foot to the top tread
        slope_len = float(np.hypot(flight, rise))
        for sy in (-1, 1):
            stringer = trimesh.creation.box((slope_len, side, 0.22))
            stringer.apply_transform(trimesh.transformations.rotation_matrix(-np.arctan2(rise, flight), (0, 1, 0)))
            stringer.apply_translation((-length / 2 + flight / 2, sy * (width / 2 - side / 2), rise / 2 - 0.05))
            parts.append((stringer, rgb, False))
            if landing > 0.05:
                for x in (-length / 2 + flight + 0.05, length / 2 - 0.05):
                    parts.append(box(0.06, 0.06, rise, at=(x, sy * (width / 2 - 0.03), rise / 2), rgb=rgb, collides=False))
    if rise > 0.4:
        for sy in (-1, 1):
            rail = trimesh.creation.cylinder(radius=0.025, height=float(np.hypot(flight, rise)), sections=8)
            rail.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2 - np.arctan2(rise, flight), (0, 1, 0)))
            rail.apply_translation((-length / 2 + flight / 2, sy * (width / 2 - 0.03), rise / 2 + 0.9))
            parts.append((rail, rail_rgb, False))
            if open_tread:
                # the photo's rails: two more bars under the handrail, parallel to it
                for drop in (0.3, 0.6):
                    bar = rail.copy()
                    bar.apply_translation((0, 0, -drop))
                    parts.append((bar, rail_rgb, False))
            for x in (-length / 2 + 0.05, -length / 2 + flight):
                post_h = 0.9 + (x + length / 2) / flight * rise
                parts.append(cyl(0.02, post_h, at=(x, sy * (width / 2 - 0.03), post_h / 2), rgb=rail_rgb, sections=8, collides=False))
    return parts


def trash_can(height, radius, rgb) -> list[Part]:
    return [cyl(radius, height * 0.92, at=(0, 0, height * 0.46), rgb=rgb, sections=20), cyl(radius * 1.08, height * 0.08, at=(0, 0, height * 0.96), rgb=rgb, sections=20)]






def traffic_signal(height, rgb) -> list[Part]:
    parts = pole(height, 0.1, rgb)
    parts.append(box(0.3, 0.3, 0.9, at=(0.25, 0, height - 0.6), rgb=(25, 25, 25), collides=False))
    for i, c in enumerate([(200, 30, 30), (220, 170, 30), (40, 200, 120)]):
        parts.append(cyl(0.09, 0.03, at=(0.25, 0.16, height - 0.3 - i * 0.28), rgb=c, axis="y", collides=False))
    return parts


def tree_variant(height, canopy_radius, canopy_bottom, trunk_radius, leaf_rgb, trunk_rgb, variant="", seed=0, stake=False, bag_rgb=None) -> list[Part]:
    if variant == "bare":
        parts = [cyl(trunk_radius, height * 0.6, at=(0, 0, height * 0.3), rgb=trunk_rgb, sections=10)]
        rng = np.random.default_rng(seed)
        for k in range(7):
            a = rng.uniform(0, 2 * np.pi)
            L = canopy_radius * rng.uniform(0.6, 1.0)
            branch = trimesh.creation.cylinder(radius=trunk_radius * 0.35, height=L * 1.4, sections=6)
            branch.apply_transform(trimesh.transformations.rotation_matrix(0.7, (np.sin(a), -np.cos(a), 0)))
            branch.apply_translation((np.cos(a) * L * 0.45, np.sin(a) * L * 0.45, height * 0.55 + rng.uniform(0, height * 0.3)))
            parts.append((branch, trunk_rgb, False))
        return parts
    parts = tree(height, canopy_radius, canopy_bottom, trunk_radius, leaf_rgb, trunk_rgb, seed=seed)
    if stake:
        parts.append(cyl(0.025, 1.8, at=(0.25, 0, 0.9), rgb=(150, 120, 80), sections=6, collides=False))
        parts.append(cyl(0.025, 1.8, at=(-0.25, 0, 0.9), rgb=(150, 120, 80), sections=6, collides=False))
    if bag_rgb:
        bag = cyl(trunk_radius + 0.22, 0.55, at=(0, 0, 0.28), rgb=tuple(bag_rgb), sections=14, collides=False)
        # a watering bag is a sack zipped round the trunk: full at the ground, gathered to the trunk at its top
        v = bag[0].vertices
        v[:, :2] *= (1 - (v[:, 2] / 0.55) * (1 - (trunk_radius + 0.03) / (trunk_radius + 0.22)))[:, None]
        bag[0].vertices = v
        bag[0].metadata["look"] = "plastic"  # green plastic sheeting
        parts.append(bag)
    return parts


# ---------------------------------------------------------------- writing
MESH = """        def Mesh "{name}" (
            {schemas}
        )
        {{
            int[] faceVertexCounts = [{counts}]
            int[] faceVertexIndices = [{indices}]
            point3f[] points = [{points}]
{extra}        }}
"""


def place(parts: list[Part], x, y, z, yaw) -> list[Part]:
    T = trimesh.transformations.rotation_matrix(yaw, (0, 0, 1))
    T[:3, 3] = (x, y, z)
    out = []
    for m, rgb, collides in parts:
        m = m.copy()
        m.apply_transform(T)
        out.append((m, rgb, collides))
    return out


LIBRARY_FILES = ("model.usda", "model_high.usda", "model_high_textures", "textures", "bark_textures", "tree_well.usda", "tree_well_textures")
_SYNCED: set = set()


def sync_library_model(source: Path, target: Path) -> None:
    """Make target (a scene's library/<asset>/) the same as the asset cache's source: every file whose content
    differs is copied, files the cache no longer has are removed. Run on every build (and by assemble_scene), so an
    edit to a model's USD in the cache reaches every placed copy."""
    import hashlib
    import shutil

    def digest(f: Path) -> str:
        return hashlib.sha1(f.read_bytes()).hexdigest()

    wanted = set()
    for name in LIBRARY_FILES:
        top = source / name
        if not top.exists():
            continue
        for f in [top] if top.is_file() else [x for x in top.rglob("*") if x.is_file()]:
            rel = f.relative_to(source)
            wanted.add(rel)
            dest = target / rel
            if not dest.exists() or dest.stat().st_size != f.stat().st_size or digest(dest) != digest(f):
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dest)
    if target.exists():
        for f in [x for x in target.rglob("*") if x.is_file()]:
            if f.relative_to(target) not in wanted:
                f.unlink()


def _library_reference(instance, prim: str, folder: Path) -> str:
    """A placed library model as a USD prim: a reference to its model.usda (kept in sync with the asset cache next to
    the objects), its transform (scale to the measured size, then the pose), and the body color it was painted."""
    if (folder, instance.library_folder) not in _SYNCED:
        # the model and the generic models its lower levels of detail are (meta.json "lod"), side by side
        meta = json.loads((instance.library_folder / "meta.json").read_text())
        # and the library models its USD references: its lower levels (meta "lod"), the shrubs in a planter ("plants")
        plants = meta.get("plants") or []
        deps = [*meta.get("lod", {}).values(), *([plants] if isinstance(plants, str) else plants)]
        for source in [instance.library_folder, *(instance.library_folder.parent / name for name in deps)]:
            sync_library_model(source, folder.parent / "library" / source.name)
        _SYNCED.add((folder, instance.library_folder))
    # USD matrices take row vectors: the transpose of the column-vector one
    rows = ", ".join("(" + ", ".join(f"{v:.6f}" for v in row) + ")" for row in instance.matrix.T)
    # the renderer takes a primvar color as linear: the photographed (sRGB) color linearized, else a dark gray car
    # rendered near white (vf03's obj0205)
    body = ""
    if instance.body_rgb is not None:
        r, g, b = srgb_to_linear(instance.body_rgb)
        body = f"            color3f primvars:body_color = ({r:.4f}, {g:.4f}, {b:.4f})\n"
    # each named part's own color (a bin's lid: lid_rgb -> primvars:lid_color), as library_usd.py wires it
    for field, rgb in sorted(getattr(instance, "part_rgbs", {}).items()):
        r, g, b = srgb_to_linear(rgb)
        body += f"            color3f primvars:{field[:-4] if field.endswith('_rgb') else field}_color = ({r:.4f}, {g:.4f}, {b:.4f})\n"
    # a tree's bark_color and leaf_color, linear already (library.tree_colors)
    for name, value in sorted(getattr(instance, "gains", {}).items()):
        body += f"            color3f primvars:{name} = ({value[0]:.4f}, {value[1]:.4f}, {value[2]:.4f})\n"
    # its options (a sapling's stakes: meta.json "options") as variant selections on the reference
    chosen = getattr(instance, "variants", {})
    variants = ("            variants = {\n" + "".join(f'                string {k} = "{v}"\n' for k, v in sorted(chosen.items())) + "            }\n") if chosen else ""
    return f"""        def Xform "{prim}" (
            instanceable = true
{variants}            prepend references = @../library/{instance.library_folder.name}/model.usda@
        )
        {{
            matrix4d xformOp:transform = ( {rows} )
            uniform token[] xformOpOrder = ["xformOp:transform"]
{body}        }}
"""


def write_object(parts: list[Part], name: str, folder: Path, doc: str, meta: dict) -> dict:
    """Write <folder>/<name>.usda (visual meshes colored, collision = each colliding part's convex hull) and .glb.
    Parts are in world (odom) coordinates already; a library model's part is a reference to its USD (copied once into
    <folder>/../library/<asset>/, which assemble_scene carries into the scene)."""
    fmt = lambda p: f"({p[0]:.3f}, {p[1]:.3f}, {p[2]:.3f})"
    visuals, hulls, scene, library = [], [], trimesh.Scene(), []
    for k, (m, rgb, collides) in enumerate(parts):
        if hasattr(m, "library_folder"):
            # a library model: a reference to its USD (as it ships, with its levels of detail), placed and scaled, its
            # body paint from the primvar body_color; instanceable, so every car of one model shares it. The .glb
            # does not copy its mesh (9 MB per bush planter): the .json names it and its placement, and
            # library.placed_meshes(meta) reads it once per model for whoever needs the geometry
            visuals.append(_library_reference(m, f"v{k}", folder))
            library.append({"asset": m.library_folder.name, "matrix": np.round(m.matrix, 6).tolist()})
            continue
        r, g, b = (c / 255 for c in rgb)
        # collides == "hull_only": a collision shape for the whole object (a library mesh's hull), never drawn
        if collides != "hull_only":
          visuals.append(
            MESH.format(
                # a part's material kind, where its object's isn't it (a young tree's watering bag is plastic, not
                # bark): its name carries the keyword scene_looks.py reads
                name=f"v{k}" + (f"_{m.metadata['look']}" if m.metadata.get("look") else ""),
                schemas='apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]',
                counts=", ".join(["3"] * len(m.faces)),
                indices=", ".join(map(str, m.faces.ravel())),
                points=", ".join(map(fmt, m.vertices)),
                extra=f"            color3f[] primvars:displayColor = [({r:.3f}, {g:.3f}, {b:.3f})]\n            int mjc:contype = 0\n            int mjc:conaffinity = 0\n",
            )
        )
        if collides:
            hull = m.convex_hull
            hulls.append(
                MESH.format(
                    name=f"h{len(hulls)}",
                    schemas='apiSchemas = ["PhysicsCollisionAPI", "MjcCollisionAPI"]',
                    counts=", ".join(["3"] * len(hull.faces)),
                    indices=", ".join(map(str, hull.faces.ravel())),
                    points=", ".join(map(fmt, hull.vertices)),
                    extra="            color3f[] primvars:displayColor = [(0.5, 0.5, 0.5)]\n            float[] primvars:displayOpacity = [0]\n",
                )
            )
        if collides == "hull_only":
            continue
        colored = m.copy()
        colored.visual = trimesh.visual.ColorVisuals(colored, face_colors=np.tile([*rgb, 255], (len(m.faces), 1)).astype(np.uint8))
        scene.add_geometry(colored, node_name=f"{name}_v{k}")
    usd = f"""#usda 1.0
(
    defaultPrim = "{name}"
    doc = "{doc}"
    metersPerUnit = 1
    upAxis = "Z"
)

def Xform "{name}"
{{
    def Scope "visuals"
    {{
{"".join(visuals)}    }}

    def Scope "collision"
    {{
{"".join(hulls)}    }}
}}
"""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.usda").write_text(usd)
    if len(scene.geometry):
        scene.export(folder / f"{name}.glb")
    else:
        (folder / f"{name}.glb").unlink(missing_ok=True)
    hull_meshes = [m.convex_hull for m, _, c in parts if c]
    meta = dict(meta, id=name, hulls=len(hull_meshes), library=library)
    (folder / f"{name}.json").write_text(json.dumps(meta, indent=1))
    return meta


BUILDERS = {
    "car": car,
    "wheelie_bin": wheelie_bin,
    "dumpster": dumpster,
    "pole": pole,
    "bollard": bollard,
    "hydrant": hydrant,
    "bench": bench,
    "planter": planter,
    "tree": tree,
    "a_frame_sign": a_frame_sign,
    "generic_block": generic_block,
}
