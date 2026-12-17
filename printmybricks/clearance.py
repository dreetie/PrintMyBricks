"""Print clearance for LEGO connections (experimental).

FDM printers make studs and pins a little too fat and holes a little too small, so
printed bricks clutch too hard or don't fit at all. This module changes the diameter
of the round connection features of a part before it is converted, and nothing else:

* round features that stick out (studs, Technic pins, bars, the tubes under bricks
  and the small pins under 1 x N plates) get thinner by ``stud_mm``;
* round holes (Technic pin holes, the inside of hollow studs and of tubes) get wider
  by ``hole_mm``.

Features are found on the geometry, not by part number: a full LDraw cylinder primitive
(a closed ring of cylinder faces) whose radius is one of the LEGO system's connection
radii. Whether it sticks out or is a hole comes from LDraw's BFC face orientation.
Every point on that cylinder's circles moves radially, so the discs, rings and edges
that close it off move along and the mesh stays closed. Partial cylinders (rounded
corners, curved slopes) and other radii (round bricks, wheels) are left alone.
"""
import numpy as np

from .builder import LDU_MM

# Connection radii in LDU (1 LDU = 0.4 mm): 4 = 3.2 mm (bars, pins under 1 x N plates,
# inside of hollow studs), 6 = 4.8 mm (studs, Technic pins and pin holes),
# 8 = 6.4 mm (tubes under 2 x N bricks, outside).
RADII = (4.0, 6.0, 8.0)
R_TOL = 0.02       # LDU
P_TOL = 0.01       # LDU, "this point is on the circle"


def _canon_axis(a):
    a = a / np.linalg.norm(a)
    k = int(np.argmax(np.abs(a)))
    return -a if a[k] < 0 else a


def find_features(flat):
    """Full connection cylinders of a flattened part.
    Returns a list of dicts: center (point on axis), axis, radius, lo, hi (axial range
    from center), kind ('pin' sticks out, 'hole', or None when the winding is unknown)."""
    groups = {}
    for poly in flat.polygons:
        s = poly.surface
        if not s or s[0] != "cyl":
            continue
        _, ctr, axis, r, _ = s
        if not any(abs(r - R) < R_TOL for R in RADII):
            continue
        ax = _canon_axis(np.asarray(axis, float))
        c = np.asarray(ctr, float)
        c = c - np.dot(c, ax) * ax                     # foot of the axis line at the origin plane
        key = tuple(np.round(np.concatenate([ax * 1e3, c * 10, [r * 100]])).astype(int))
        groups.setdefault(key, (ax, c, r, []))[3].append(poly)
    feats = []
    for ax, c, r, polys in groups.values():
        # one axis can hold several features (a stud on top, a hole underneath):
        # split where the cylinder faces don't touch along the axis
        spans = sorted((((p.pts - c) @ ax).min(), ((p.pts - c) @ ax).max(), i)
                       for i, p in enumerate(polys))
        runs, top = [], None
        for lo, hi, i in spans:
            if top is None or lo > top + P_TOL:
                runs.append([])
                top = hi
            runs[-1].append(polys[i])
            top = max(top, hi)
        for run in runs:
            f = _feature(ax, c, r, run)
            if f:
                feats.append(f)
    return feats


def _feature(ax, c, r, polys):
    P = np.concatenate([p.pts for p in polys])
    d = P - c
    a = d @ ax
    rad = d - np.outer(a, ax)
    u = rad[np.argmax(np.linalg.norm(rad, axis=1))]
    u = u / np.linalg.norm(u)
    v = np.cross(ax, u)
    ang = np.sort(np.unique(np.round(np.arctan2(rad @ v, rad @ u), 4)))
    if len(ang) < 8:
        return None
    gaps = np.diff(np.concatenate([ang, [ang[0] + 2 * np.pi]]))
    if gaps.max() > np.radians(30):
        return None                                    # not a full circle
    vote = 0.0
    for p in polys:
        if not p.bfc:
            continue
        q = p.pts
        n = np.cross(q[1] - q[0], q[2] - q[0])
        m = q.mean(axis=0) - c
        m = m - np.dot(m, ax) * ax
        vote += np.sign(np.dot(n, m))
    kind = "pin" if vote > 0 else "hole" if vote < 0 else None
    return {"center": c, "axis": ax, "radius": float(r), "lo": float(a.min()),
            "hi": float(a.max()), "kind": kind, "polys": polys}


def _safe(flat, starts, hit, rad, rr, ax):
    """Can this feature move without tearing the part? Every polygon that touches a
    moving point must come from an LDraw circle primitive (hand-made triangles and
    junction primitives such as cylj4x8.dat would be bent), and no edge may run from a
    moving point along the circle's tangent (an ndis square that touches the circle:
    moving the point would push it through the neighbouring face)."""
    for i, poly in enumerate(flat.polygons):
        k = starts[i]
        h = hit[k:k + len(poly.pts)]
        if not h.any() or h.all():
            continue
        if poly.prim is None:
            return False
        n = len(poly.pts)
        for j in np.where(h)[0]:
            for q in ((j - 1) % n, (j + 1) % n):
                if h[q]:
                    continue
                e = poly.pts[q] - poly.pts[j]
                le = np.linalg.norm(e)
                if le < 1e-9 or abs(np.dot(e, ax)) > 1e-3 * le:
                    continue
                if abs(np.dot(e / le, rad[k + j] / rr[k + j])) < 0.05:
                    return False
    return True


def apply_clearance(flat, stud_mm=0.0, hole_mm=0.0):
    """Change the diameter of connection features in place (see module doc).
    stud_mm: how much thinner studs/pins/tubes get (diameter, mm; negative = fatter).
    hole_mm: how much wider holes get (diameter, mm; negative = tighter).
    Returns a summary dict: pins, holes (features changed), skipped (found but left
    alone because moving them would tear the part, or the winding is unknown)."""
    stats = {"pins": 0, "holes": 0, "skipped": 0, "stud_mm": stud_mm, "hole_mm": hole_mm}
    if not stud_mm and not hole_mm:
        return stats
    feats = find_features(flat)
    if not feats:
        return stats
    # every point that can move: polygon corners, line ends
    arrays = [p.pts for p in flat.polygons] + list(flat.lines) + list(flat.cond_lines)
    sizes = [len(a) for a in arrays]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    P = np.concatenate(arrays).astype(float)
    move = np.zeros_like(P)
    moved = np.zeros(len(P), dtype=bool)
    for f in feats:
        dr = {"pin": -stud_mm, "hole": hole_mm}.get(f["kind"], 0) / 2 / LDU_MM   # radius change, LDU
        if not dr:
            stats["skipped"] += f["kind"] is None
            continue
        c, ax, r = f["center"], f["axis"], f["radius"]
        d = P - c
        a = d @ ax
        rad = d - np.outer(a, ax)
        rr = np.linalg.norm(rad, axis=1)
        hit = ((np.abs(rr - r) < P_TOL) & (a > f["lo"] - P_TOL) & (a < f["hi"] + P_TOL) & ~moved)
        if not _safe(flat, starts, hit, rad, rr, ax):
            stats["skipped"] += 1
            continue
        stats["pins" if f["kind"] == "pin" else "holes"] += 1
        move[hit] = rad[hit] / rr[hit][:, None] * dr
        moved |= hit
        for circ in flat.circles:
            h = np.dot(circ.center - c, ax)
            off = circ.center - c - h * ax
            if (abs(abs(np.dot(circ.normal, ax)) - 1) < 1e-6 and np.linalg.norm(off) < P_TOL
                    and abs(circ.radius - r) < P_TOL and f["lo"] - P_TOL < h < f["hi"] + P_TOL):
                circ.radius = r + dr
        for poly in f["polys"]:
            s = poly.surface
            poly.surface = (s[0], s[1], s[2], s[3] + dr, s[4])
    P = P + move
    npoly, nlines = len(flat.polygons), len(flat.lines)
    for i in range(len(sizes)):
        new = P[starts[i]:starts[i + 1]]
        if i < npoly:
            flat.polygons[i].pts = new
        elif i < npoly + nlines:
            flat.lines[i - npoly] = new
        else:
            flat.cond_lines[i - npoly - nlines] = new
    return stats
