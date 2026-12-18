"""Print fit for LEGO connections: per-feature clearance and print scale.

FDM printers make studs and pins a little too fat and holes a little too small, so
printed bricks clutch too hard or don't fit at all, and every printer is different.
This module changes the size of the connection features of a part before it is
converted, one setting per kind of feature (CATEGORIES), and nothing else:

* features that stick out (studs, tubes, bars, Technic pins, axles) get thinner;
* holes (Technic pin holes, hollow studs, axle holes) get wider.

Every value is a change of diameter (or width, for axles) in mm; negative values make
a feature fatter or a hole tighter. Round features are found on the geometry: a full
LDraw cylinder primitive (a closed ring of cylinder faces) whose radius is one of the
LEGO system's connection radii, sticking out or a hole by LDraw's BFC face
orientation, sorted into a category by radius and by the LDraw primitive it came from
(stud.dat, connhole.dat, ...). Every point on that cylinder's circles moves radially,
so the discs, rings and edges that close it off move along and the mesh stays closed.
Axles and axle holes are the LDraw axle primitives (axle*.dat, axl*hole.dat, bush.dat):
their cross-shaped walls move along their normals, the round tips stay where they meet
the rest of the part. Partial cylinders (rounded corners, curved slopes) and other
radii (round bricks, wheels) are left alone.

Print scale: the clearance is divided by the scale, and the outputs (STL, OBJ, USD,
STEP, 3MF) are scaled when they are written (flat.print_scale), so the clearance is the
same number of real millimetres in the scaled print: a printer's error doesn't grow
with the part. The flattened part itself stays in LDU, because the smoothing and the
closing of gaps work with tolerances in LDU.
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


CATEGORIES = (
    # key, label, what it changes
    ("stud", "Studs", "studs on top (and the outside of hollow studs): thinner"),
    ("tube", "Tubes", "tubes under bricks and plates (outside): thinner"),
    ("bar", "Bars", "bars and the small pins under 1 x N plates: thinner"),
    ("barhole", "Bar holes", "inside of hollow studs and Technic pins: wider"),
    ("pin", "Technic pins", "Technic pins: thinner"),
    ("pinhole", "Pin holes", "Technic pin holes (and their countersinks): wider"),
    ("axle", "Axles", "Technic axle arms: thinner"),
    ("axlehole", "Axle holes", "Technic axle holes: wider"),
)
KEYS = tuple(c[0] for c in CATEGORIES)
HOLES = {"barhole", "pinhole", "axlehole"}
MAX_MM = 1.0          # a larger change is a typo, not a printer setting
MIN_SCALE, MAX_SCALE = 0.25, 4.0


def normalize(fit):
    """A fit setting as a dict {category: mm, ..., "scale": factor}.
    Accepts None, the old (stud_mm, hole_mm) pair, or a dict with some of the keys
    (missing ones are 0, scale 1). Raises ValueError for values out of range."""
    out = {k: 0.0 for k in KEYS}
    out["scale"] = 1.0
    if not fit:
        return out
    if isinstance(fit, (tuple, list)):
        stud, hole = (list(fit) + [0, 0])[:2]
        for k in KEYS:
            out[k] = float(hole if k in HOLES else stud or 0)
        return out
    for k in KEYS:
        v = fit.get(k)
        if v not in (None, ""):
            out[k] = float(v)
            if abs(out[k]) > MAX_MM:
                raise ValueError(f"{k} clearance {out[k]} mm: above {MAX_MM} mm is not sensible, "
                                 "use tenths of a mm, e.g. 0.1")
    if fit.get("scale") not in (None, ""):
        out["scale"] = float(fit["scale"])
        if not MIN_SCALE <= out["scale"] <= MAX_SCALE:
            raise ValueError(f"print scale {out['scale']:g} is out of range "
                             f"({MIN_SCALE:g} to {MAX_SCALE:g})")
    return out


def is_active(fit):
    """Does this fit change anything?"""
    if not fit:
        return False
    f = normalize(fit)
    return f["scale"] != 1.0 or any(f[k] for k in KEYS)


def _src_name(polys):
    names = [p.src[0] for p in polys if p.src]
    return max(set(names), key=names.count) if names else ""


def category(feature):
    """Fit category of a round feature from find_features, or None (left alone)."""
    r, kind, src = round(feature["radius"]), feature["kind"], _src_name(feature["polys"])
    if kind == "pin":
        if r == 8:   # a Technic pin's collar goes with the pin
            return "pin" if src.startswith(("con", "peg", "pin")) else "tube"
        if r == 4:
            return "bar"
        return "pin" if src.startswith(("con", "peg", "pin")) else "stud"
    if kind == "hole":
        if r == 4:
            return "barhole"
        if src.startswith("stud"):
            return None          # the inside of a tube: nothing clutches there
        return "pinhole"
    return None


def _safe(flat, starts, hit, rad, rr, ax, cat=None):
    """Can this feature move without tearing the part? Every polygon that touches a
    moving point must come from an LDraw circle primitive (hand-made triangles and
    junction primitives such as cylj4x8.dat would be bent), and no edge may run from a
    moving point along the circle's tangent (an ndis square that touches the circle:
    moving the point would push it through the neighbouring face). Technic pins are
    the exception: their slots are hand-made faces of the pin primitive (connect.dat,
    confric.dat), and they run along the radius, so they stay flat."""
    for i, poly in enumerate(flat.polygons):
        k = starts[i]
        h = hit[k:k + len(poly.pts)]
        if not h.any() or h.all():
            continue
        if poly.prim is None and not (cat == "pin" and poly.src and poly.src[0].startswith("con")):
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


# ---------------------------------------------------------------- axles
AXLE_SRC = ("axl", "bush")    # axle.dat, axleend*.dat, axl2hole.dat, axlehol8.dat, bush.dat ...
AXLE_R = 6.0                  # LDU: the round tips of the cross; they stay put
A_TOL = 0.02


def _axle_axis(flat, idx, M, t):
    """The primitive's axle axis: the local axis that most of its faces lie close
    around (axle primitives use local Y, bush.dat local Z). Returns (axis, foot point)."""
    best, t = ((0, 0), None, None), np.asarray(t, float)
    for col in (1, 0, 2):                     # local Y first: it wins a tie
        e = np.asarray(M[:, col], float)
        if np.linalg.norm(e) < 1e-9:
            continue
        ax = _canon_axis(e)
        c = t - np.dot(t, ax) * ax
        inside = walls = 0
        for i in idx:
            q = flat.polygons[i].pts
            d = q - c
            if np.linalg.norm(d - np.outer(d @ ax, ax), axis=1).max() > AXLE_R + A_TOL:
                continue
            inside += 1
            n = np.cross(q[1] - q[0], q[2] - q[0])
            ln = np.linalg.norm(n)
            walls += ln > 1e-12 and abs(np.dot(n, ax)) < 1e-3 * ln
        if (inside, walls) > best[0]:
            best = ((inside, walls), ax, c)
    return best[1], best[2]


def find_axles(flat):
    """Axles and axle holes: the polygons of LDraw axle primitives, grouped by axis line.
    Returns dicts: axis, center, kind ('axle' or 'axlehole'), polys (indices)."""
    groups, inst = {}, {}
    for i, poly in enumerate(flat.polygons):
        if not poly.src or not poly.src[0].startswith(AXLE_SRC):
            continue
        inst.setdefault(poly.src[1], []).append(i)
    for sid, idx in inst.items():
        ax, c = _axle_axis(flat, idx, *flat.src_frames[sid])
        if ax is None:
            continue
        key = tuple(np.round(np.concatenate([ax * 1e3, c * 10])).astype(int))
        groups.setdefault(key, (ax, c, []))[2].extend(idx)
    out = []
    for ax, c, idx in groups.values():
        vote, walls = 0.0, []
        for i in idx:
            q = flat.polygons[i].pts
            d = q - c
            rad = d - np.outer(d @ ax, ax)
            if np.linalg.norm(rad, axis=1).max() > AXLE_R + A_TOL:
                continue                                   # flange or other part of a bush
            n = np.cross(q[1] - q[0], q[2] - q[0])
            ln = np.linalg.norm(n)
            if ln < 1e-12 or abs(np.dot(n, ax)) > 1e-3 * ln:
                continue                                   # not a wall (end cap)
            if not flat.polygons[i].bfc:
                vote = None
                break
            walls.append(i)
            vote += np.sign(np.dot(n, rad.mean(axis=0)))
        if not walls or vote is None or abs(vote) < 0.5 * len(walls):
            continue
        out.append({"axis": ax, "center": c, "kind": "axle" if vote > 0 else "axlehole",
                    "polys": idx, "walls": walls})
    return out


def _axle_moves(flat, f, d, P, starts, pkey):
    """Offsets (LDU) that move the walls of axle (hole) f into the material by d.
    The round tips stay put (the rest of the part meets them there), so a point whose
    wall runs to a tip slides along that wall: it stays on the line the part's own
    faces may meet it on. Returns {point key: offset}, or None when nothing can move."""
    ax, c = f["axis"], f["center"]

    def radial(k):
        q = P[k] - c
        return q - np.dot(q, ax) * ax

    normals, tips = {}, {}
    for i in f["walls"]:
        q = flat.polygons[i].pts
        n = np.cross(q[1] - q[0], q[2] - q[0])
        n = n - np.dot(n, ax) * ax
        n /= np.linalg.norm(n)
        keys = [pkey[starts[i] + j] for j in range(len(q))]
        flat2d = [radial(k[1]) for k in keys]
        for j, k in enumerate(keys):
            # the wall's other side: a corner at a different place around the axis
            other = [m for m in range(len(q)) if np.linalg.norm(flat2d[m] - flat2d[j]) > 1e-6]
            if other and np.linalg.norm(flat2d[other[0]]) > AXLE_R - A_TOL:
                t = flat2d[other[0]] - flat2d[j]
                tips.setdefault(k, []).append((t / np.linalg.norm(t), np.linalg.norm(t)))
            else:
                normals.setdefault(k, []).append(n)
    # corners the rest of the part uses too stay put, so nothing else gets bent
    mine = set(f["polys"])
    shared = {pkey[starts[i] + j][0] for i, poly in enumerate(flat.polygons) if i not in mine
              for j in range(len(poly.pts))}
    moves = {}
    for k in set(normals) | set(tips):
        rad = radial(k[1])
        r = np.linalg.norm(rad)
        if r > AXLE_R - A_TOL or k not in normals or k[0] in shared:
            continue                                       # a tip: touches the part
        N = np.unique(np.round(np.array(normals[k]), 6), axis=0)
        if k in tips:                                      # slide along the tip wall
            t, length = tips[k][0]
            nt = N @ t
            if np.abs(nt).max() < 1e-3:
                continue
            lam = -d * nt.sum() / (nt @ nt)
            if abs(lam) > 0.8 * length:
                continue                                   # the wall is too short for it
            o = t * lam
        else:
            o = np.linalg.lstsq(N, -d * np.ones(len(N)), rcond=None)[0]
            o = o - np.dot(o, ax) * ax
            if np.linalg.norm(rad + o) > AXLE_R - A_TOL:
                continue                                   # would reach past the tips
        moves[k[0]] = o
    return moves or None


# ---------------------------------------------------------------- apply
def apply_fit(flat, fit):
    """Apply a fit setting (see normalize) to a flattened part in place: clearance per
    category, and flat.print_scale for the writers. Returns a summary dict: pins, holes (features
    changed), skipped (found but left alone: moving would tear the part, or the winding
    is unknown), by_category {key: count}, scale."""
    fit = normalize(fit)
    s = fit["scale"]
    stats = {"pins": 0, "holes": 0, "skipped": 0, "by_category": {}, "scale": s}
    if any(fit[k] for k in KEYS):
        _clearance(flat, {k: fit[k] / s for k in KEYS}, stats)
    flat.print_scale = s
    return stats


def apply_clearance(flat, stud_mm=0.0, hole_mm=0.0):
    """Old two-value form: stud_mm for everything that sticks out, hole_mm for holes."""
    return apply_fit(flat, (stud_mm, hole_mm))


def _clearance(flat, mm, stats):
    # every point that can move: polygon corners, line ends
    arrays = [p.pts for p in flat.polygons] + list(flat.lines) + list(flat.cond_lines)
    if not arrays:
        return
    sizes = [len(a) for a in arrays]
    starts = np.concatenate([[0], np.cumsum(sizes)])
    P = np.concatenate(arrays).astype(float)
    move = np.zeros_like(P)
    moved = np.zeros(len(P), dtype=bool)
    count = stats["by_category"]
    for f in find_features(flat):
        cat = category(f)
        dr = (mm.get(cat, 0) if cat else 0) / 2 / LDU_MM      # radius change, LDU
        if not dr:
            stats["skipped"] += f["kind"] is None
            continue
        dr = dr if cat in HOLES else -dr
        c, ax, r = f["center"], f["axis"], f["radius"]
        d = P - c
        a = d @ ax
        rad = d - np.outer(a, ax)
        rr = np.linalg.norm(rad, axis=1)
        hit = ((np.abs(rr - r) < P_TOL) & (a > f["lo"] - P_TOL) & (a < f["hi"] + P_TOL) & ~moved)
        if not _safe(flat, starts, hit, rad, rr, ax, cat):
            stats["skipped"] += 1
            continue
        stats["holes" if cat in HOLES else "pins"] += 1
        count[cat] = count.get(cat, 0) + 1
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
    if mm.get("axle") or mm.get("axlehole"):
        # identical points share a key, so a corner moves once for every face it is on
        _, first = np.unique(np.round(P, 4), axis=0, return_inverse=True)
        first = first.ravel()
        rep = np.zeros(first.max() + 1, dtype=int)
        rep[first[::-1]] = np.arange(len(P))[::-1]
        pkey = [(int(g), int(rep[g])) for g in first]
        for f in find_axles(flat):
            d = mm.get(f["kind"], 0) / 2 / LDU_MM
            if not d:
                continue
            moves = _axle_moves(flat, f, d, P, starts, pkey)
            if moves is None:
                stats["skipped"] += 1
                continue
            stats["holes" if f["kind"] == "axlehole" else "pins"] += 1
            count[f["kind"]] = count.get(f["kind"], 0) + 1
            for idx, (g, _) in enumerate(pkey):
                if g in moves and not moved[idx]:
                    move[idx] = moves[g]
                    moved[idx] = True
            for i in f["polys"]:
                flat.polygons[i].surface = None             # walls are no longer on it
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


def scale_shape(shape, s):
    """A CAD shape scaled by s about the origin (print scale of a STEP solid)."""
    if s == 1.0:
        return shape
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Transform
    from OCP.gp import gp_Pnt, gp_Trsf
    t = gp_Trsf()
    t.SetScale(gp_Pnt(0, 0, 0), s)
    return BRepBuilderAPI_Transform(shape, t, True).Shape()


# ---------------------------------------------------------------- command line
def add_cli_args(ap):
    """--stud-clearance/--hole-clearance (all features at once), --fit (a saved fit
    profile, JSON as the web page exports it, or KEY=MM pairs) and --scale."""
    ap.add_argument("--stud-clearance", type=float, default=0.0, metavar="MM",
                    help="For 3D printing: make everything that sticks out (studs, tubes, bars, pins, "
                         "axles) this much thinner (diameter, mm); try 0.1")
    ap.add_argument("--hole-clearance", type=float, default=0.0, metavar="MM",
                    help="For 3D printing: make holes (pin, axle and bar holes) this much wider "
                         "(diameter, mm); try 0.15")
    ap.add_argument("--fit", action="append", default=[], metavar="FILE|KEY=MM",
                    help="per-feature clearance: a fit profile .json saved from the web page, or "
                         "KEY=MM with KEY one of " + ", ".join(KEYS) + "; repeatable, overrides "
                         "--stud-clearance/--hole-clearance")
    ap.add_argument("--scale", type=float, default=None, metavar="FACTOR",
                    help="print scale, e.g. 1.2 for 120%%; clearances stay in real mm")


def from_cli_args(a):
    """The fit dict for parsed add_cli_args arguments."""
    import json
    fit = normalize((a.stud_clearance, a.hole_clearance))
    for item in a.fit:
        if "=" in item and not item.lower().endswith(".json"):
            k, v = item.split("=", 1)
            if k.strip() not in KEYS + ("scale",):
                raise SystemExit(f"--fit: unknown feature {k!r}; use one of {', '.join(KEYS)}")
            fit = normalize({**fit, k.strip(): v})
        else:
            with open(item, encoding="utf-8") as f:
                prof = json.load(f)
            fit = normalize({**fit, **(prof.get("fit") or prof)})
    if a.scale is not None:
        fit = normalize({**fit, "scale": a.scale})
    return fit


def describe(stats):
    """One line about what apply_fit changed, for command line output."""
    if not stats:
        return ""
    parts = [f"{n} {dict((k, l) for k, l, _ in CATEGORIES)[k].lower()}"
             for k, n in sorted(stats.get("by_category", {}).items())]
    line = ("clearance: " + ", ".join(parts)) if parts else "clearance: nothing changed"
    if stats.get("skipped"):
        line += f", {stats['skipped']} left as they are (can't move without tearing the part)"
    if stats.get("scale", 1.0) != 1.0:
        line += f"; scale {stats['scale'] * 100:g}%"
    return line
