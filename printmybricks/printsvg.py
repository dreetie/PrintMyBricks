"""The printed pattern of a part (minifig torso, tile, dish 3961ps0) as a flat SVG drawing.

LDraw draws a print as polygons in fixed colours on the part's surface. They are looked at
straight on, per printed side ("view"), and joined into one shape per colour:

* `find_views` groups the printed polygons by the way they face. A view looks along an
  axis (front, top, ...) or square onto a sloped face, so flat prints keep their true
  size. Slightly curved ones (dishes, torso edges) come out as seen from there.
* prints that go round a strongly curved surface (most minifig heads, helmets) would be
  squeezed at the sides: they need unrolling first and are left out, with a note.
* `write_print_svgs` writes one SVG per view in millimetres, a named group per colour.
  The part's own colour isn't drawn: it's the see-through background.

LDraw's curves are short straight lines, and so are the ones in the SVG.
"""
import os
from xml.sax.saxutils import escape, quoteattr

import numpy as np

from .builder import LDU_MM
from .printcolours import neck_mark

VIEW_COS = 0.5        # polygons up to 60 degrees off the viewing direction belong to a view
SNAP_COS = 0.978      # a view within 12 degrees of an axis looks along that axis
FLAT = 0.85           # seen area / real area below this: too curved to draw flat
WRAP_COS = 0.82       # views meeting at less than 35 degrees: one print going round a curve
GRID = 1e-3           # LDU: corners this close are the same point
GAP = 0.01            # LDU (0.004 mm): hairline gaps between LDraw's polygons are closed
TINY = 1.0            # LDU2 (0.16 mm2): a side with less print than this is a stray sliver
MIN_OVERLAP = 0.01    # LDU2: smaller overlaps between colours are rounding
CURVED_NOTE = "is too curved to draw flat (it needs unrolling first), so it is not in the SVG"

# LDraw's frame: -Y is up, -Z the front
AXES = {"front": (0, 0, -1), "back": (0, 0, 1), "left": (-1, 0, 0), "right": (1, 0, 0),
        "top": (0, -1, 0), "bottom": (0, 1, 0)}


class View:
    """One printed side. members: indices into the printed polygons; flat: seen area /
    real area; right, up: the drawing's axes in the part's frame."""

    def __init__(self, normal, members, flat):
        self.normal, self.members, self.flat = normal, members, flat
        up = np.array([0.0, -1.0, 0.0])
        if abs(normal @ up) > 0.99:
            up = np.array([0.0, 0.0, 1.0])      # seen from above or below: front side down
        up = up - (up @ normal) * normal
        self.up = up / np.linalg.norm(up)
        self.right = np.cross(self.up, normal)
        # the name: "front", or "front-top" for a slope
        self.name = "-".join(n for n, a in AXES.items() if normal @ np.array(a) > 0.35)


def _printed(flat):
    """(points, colour, unit normal, area) of every printed polygon, normals pointing out."""
    pts = [p for poly in flat.polygons for p in poly.pts]
    if not pts:
        return []
    middle = (np.min(pts, axis=0) + np.max(pts, axis=0)) / 2
    out = []
    for poly in flat.polygons:
        p = np.asarray(poly.pts, float)
        if len(p) < 3 or poly.color in (16, 24) or neck_mark(poly):
            continue
        n = sum(np.cross(p[k] - p[0], p[k + 1] - p[0]) for k in range(1, len(p) - 1)) / 2
        area = np.linalg.norm(n)
        if area < 1e-9:
            continue
        n = n / area
        if not poly.bfc and n @ (p.mean(axis=0) - middle) < 0:
            n = -n                               # winding unknown: away from the middle
        out.append((p, poly.color, n, area))
    return out


def _direction(normals, areas):
    """The direction from which most of the print is seen."""
    seeds = np.array(list(AXES.values()), float)
    big = np.unique(np.round(normals[np.argsort(-areas)[:200]], 3), axis=0)
    seeds = np.concatenate([seeds, big / np.linalg.norm(big, axis=1)[:, None]])
    dots = seeds @ normals.T
    best = seeds[np.argmax(np.where(dots > VIEW_COS, dots, 0) @ areas)]
    for _ in range(3):
        m = normals @ best > VIEW_COS
        mean = (normals[m] * areas[m, None]).sum(axis=0)
        best = mean / np.linalg.norm(mean)
    for a in AXES.values():
        if best @ np.array(a) > SNAP_COS:
            return np.array(a, float)
    return best


def _touch(a, b, printed):
    """Does the print run on from view a into view b over a smoothly curved surface?"""
    corners = {}
    for i in a.members:
        for c in np.round(printed[i][0], 2) + 0.0:
            corners.setdefault(tuple(c), []).append(printed[i][2])
    return any(n @ printed[j][2] > WRAP_COS
               for j in b.members for c in np.round(printed[j][0], 2) + 0.0
               for n in corners.get(tuple(c), ()))


def find_views(flat):
    """The printed sides of a flattened part: (views to draw, views that are too curved,
    the printed polygons)."""
    printed = _printed(flat)
    if not printed:
        return [], [], []
    normals = np.array([p[2] for p in printed])
    areas = np.array([p[3] for p in printed])
    left = np.arange(len(printed))
    views = []
    while len(left):
        d = _direction(normals[left], areas[left])
        dots = normals[left] @ d
        m = dots > VIEW_COS
        members = left[m]
        seen = float((dots[m] * areas[members]).sum())
        if areas[members].sum() >= TINY or not views:
            views.append(View(d, members, seen / areas[members].sum()))
        left = left[~m]
    curved = {i for i, v in enumerate(views) if v.flat < FLAT}
    for i in range(len(views)):
        for j in range(i):
            if _touch(views[i], views[j], printed):
                curved |= {i, j}
    good = [v for i, v in enumerate(views) if i not in curved]
    names = {}
    for v in good:                               # two different slopes facing the same way
        names[v.name] = names.get(v.name, 0) + 1
        if names[v.name] > 1:
            v.name += f"-{names[v.name]}"
    return good, [views[i] for i in sorted(curved)], printed


def _areas(shape):
    """Only the polygons of a shapely shape (an intersection can also hold lines)."""
    from shapely.geometry import MultiPolygon
    parts = getattr(shape, "geoms", [shape])
    return MultiPolygon([q for g in parts for q in getattr(g, "geoms", [g])
                         if q.geom_type == "Polygon" and not q.is_empty])


def view_shapes(view, printed):
    """The drawing of one view: {LDraw colour: shapely MultiPolygon}, in LDU with y up,
    largest colour first. Where colours overlap, the one in front stays."""
    import shapely
    from shapely.geometry import Polygon
    from shapely.strtree import STRtree
    pieces = {}
    for i in view.members:
        p, colour, n, _ = printed[i]
        q = Polygon(np.c_[p @ view.right, p @ view.up])
        if not q.is_valid:
            q = q.buffer(0)
        if q.area > 1e-9:
            pieces.setdefault(colour, []).append((q, n, p[0]))
    shapes = {}
    for colour, items in pieces.items():
        s = shapely.union_all([q for q, _, _ in items], grid_size=GRID)
        # LDraw's polygons don't always meet exactly: close hairline gaps
        s = s.buffer(GAP, join_style="mitre").buffer(-GAP, join_style="mitre")
        shapes[colour] = _areas(s.simplify(GRID))

    def depth(colour, xy):
        """How far to the front this colour lies at a point of the drawing."""
        items = pieces[colour]
        q, n, p = items[trees[colour].nearest(xy)]
        at = view.right * xy.x + view.up * xy.y
        return (p - at) @ n / (view.normal @ n)

    trees = {c: STRtree([q for q, _, _ in items]) for c, items in pieces.items()}
    codes = list(shapes)
    for i, a in enumerate(codes):
        for b in codes[:i]:
            for o in _areas(shapely.intersection(shapes[a], shapes[b], grid_size=GRID)).geoms:
                if o.area < MIN_OVERLAP:
                    continue
                at = o.representative_point()
                behind = b if depth(a, at) > depth(b, at) else a
                shapes[behind] = _areas(shapely.difference(shapes[behind], o, grid_size=GRID))
    shapes = {c: s for c, s in shapes.items() if not s.is_empty}
    return dict(sorted(shapes.items(), key=lambda cs: -cs[1].area))


def _path(shape, scale, x0, y1):
    """SVG path data of a MultiPolygon, y down."""
    out = []
    for poly in shape.geoms:
        for ring in (poly.exterior, *poly.interiors):
            xy = np.asarray(ring.coords)[:-1]
            pts = [f"{(x - x0) * scale:.3f} {(y1 - y) * scale:.3f}" for x, y in xy]
            out.append("M" + "L".join(pts) + "Z")
    return "".join(out)


def svg_text(shapes, colours, title, scale=1.0):
    """The SVG of one view, true to size in mm. colours: LDraw code -> (name, '#RRGGBB')."""
    from .assembly import colour_info
    from .credits import ATTRIBUTION
    k = LDU_MM * scale
    b = np.array([s.bounds for s in shapes.values()])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    w, h = (x1 - x0) * k, (y1 - y0) * k
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape"'
             f' width="{w:.3f}mm" height="{h:.3f}mm" viewBox="0 0 {w:.3f} {h:.3f}">',
             f"  <title>{escape(title)}</title>",
             f"  <desc>{escape(ATTRIBUTION)}</desc>"]
    for code, shape in shapes.items():
        name, rgb = colour_info(colours, code)
        lines += [f'  <g id="colour-{code}" inkscape:groupmode="layer" inkscape:label={quoteattr(name)}'
                  f' fill="{rgb}" fill-rule="evenodd">',
                  f"    <title>{escape(name)}</title>",
                  f'    <path d="{_path(shape, k, x0, y1)}"/>',
                  "  </g>"]
    return "\n".join(lines + ["</svg>"]) + "\n"


def write_print_svgs(flat, colours, base, name, scale=1.0):
    """Write <base>-print-<view>.svg for every printed side of a flattened part.
    Returns {"views": [names], "files": [paths], "notes": [what was left out]}."""
    good, curved, printed = find_views(flat)
    out = {"views": [], "files": [], "notes": []}
    for v in good:
        shapes = view_shapes(v, printed)
        if not shapes:
            continue
        path = f"{base}-print-{v.name}.svg"
        with open(path, "w", encoding="utf-8") as f:
            f.write(svg_text(shapes, colours, f"{name}, print on the {v.name}", scale))
        out["views"].append(v.name)
        out["files"].append(path)
    if curved:
        out["notes"].append(("Part of the print " if out["files"] else "The print ") + CURVED_NOTE)
    return out
