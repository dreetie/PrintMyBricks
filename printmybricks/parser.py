"""Flatten an LDraw file into world-space polygons, plus the analytic circles and
curved surfaces implied by standard LDraw primitives."""
import os
import re
import numpy as np

PRIM_RE = re.compile(
    r"^(?:(48|8)[\\/])?(\d+)-(\d+)(cyli2?|cylo|disc|ndis|edge|ring(\d+)|rin(\d+)|con(\d+))\.dat$",
    re.I)


class Circle:
    __slots__ = ("center", "normal", "radius", "seg")

    def __init__(self, center, normal, radius, seg):
        self.center, self.normal, self.radius, self.seg = center, normal, radius, seg


class Polygon:
    """pts: corners in world space. bfc: True when the part's BFC statements give the
    polygon's front side; pts are then ordered counter-clockwise seen from the front
    (outside), so the right-handed normal (p1-p0)x(p2-p0) points out. False: winding
    unknown (file not BFC certified), pts as written."""
    __slots__ = ("pts", "surface", "color", "prim", "bfc", "src")

    def __init__(self, pts, surface, color, prim=None, bfc=False, src=None):
        self.pts, self.surface, self.color, self.prim, self.bfc = pts, surface, color, prim, bfc
        self.src = src   # (name, instance) of the outermost non-circle primitive it came
        #                  from, e.g. ("stud", 3), ("axlehole", 7); see Flattened.src_frames


class Flattened:
    def __init__(self):
        self.polygons = []
        self.circles = []
        self.lines = []        # type 2: hard edges drawn by the part author
        self.cond_lines = []   # type 5: conditional lines, i.e. edges meant to look smooth
        self.missing = set()
        self.files = set()     # paths of every file read, for the credits (credits.py)
        self.title = ""
        self.n_prims = 0
        self.print_scale = 1.0  # outputs are scaled by this when written (clearance.py)
        self.src_frames = {}   # primitive instance -> (M, t) of Polygon.src (clearance.py)


def _circle_frame(M, t, y, r):
    """Map local circle {x^2+z^2=r^2, y=y} through (M,t); return Circle params or None."""
    ex, ez = M[:, 0], M[:, 2]
    lx, lz = np.linalg.norm(ex), np.linalg.norm(ez)
    if lx < 1e-9 or abs(lx - lz) > 1e-3 * lx or abs(np.dot(ex, ez)) > 1e-3 * lx * lz:
        return None
    n = np.cross(ez, ex)  # local +y direction for a proper rotation
    n = n / np.linalg.norm(n)
    center = M @ np.array([0.0, y, 0.0]) + t
    return center, n, r * lx, ex / lx


def _parse_floats(tok):
    return [float(x) for x in tok]


def flatten(lib, filename, color=16, hires=None):
    """hires: None, or a set of primitive instance numbers to keep low-res. Every other
    circle primitive is swapped for LDraw's 48-segment version (p/48/) where one exists.
    Used for mesh export; the STEP builder rebuilds true curves anyway. Each polygon's
    .prim is the number of the outermost circle primitive it came from (or None)."""
    out = Flattened()
    _walk(lib, filename, np.eye(3), np.zeros(3), color, out, None, None, depth=0, hires=hires)
    return out


def _bfc_flags(tok):
    """The keywords of a '0 BFC ...' line (upper case), or None for other lines."""
    if len(tok) >= 2 and tok[0] == "0" and tok[1].upper() == "BFC":
        return [x.upper() for x in tok[2:]]
    return None


def _walk(lib, name, M, t, color, out, surface, relative_to, depth, hires=None, prim=None,
          invert=False, certified=True, src=None):
    """invert: the accumulated BFC inversion of this file (INVERTNEXT and mirroring
    matrices above it). certified: every file above this one is BFC certified, so the
    winding of this file's polygons can be trusted if it is certified too."""
    path = lib.find(name, relative_to)
    if path is None:
        out.missing.add(name)
        return
    with open(path, encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    out.files.add(path)
    if src is None and depth > 0 and os.path.basename(os.path.dirname(path)).lower() == "p":
        base = os.path.splitext(os.path.basename(path))[0].lower()
        if not PRIM_RE.match(base + ".dat"):
            # a connection primitive (stud, axlehole, peghole, ...) or another one
            src = (base, len(out.src_frames))
            out.src_frames[src[1]] = (M, t)
    if depth == 0 and lines:
        out.title = lines[0][2:].strip() if lines[0].startswith("0") else ""
    # BFC (back face culling) state, see https://www.ldraw.org/article/415.html
    file_certified = None      # None until the file says CERTIFY or NOCERTIFY
    ccw = True                 # current winding of this file's polygons
    invert_next = False
    for line in lines:
        tok = line.split()
        if not tok:
            continue
        kind = tok[0]
        flags = _bfc_flags(tok)
        if flags is not None:
            if "NOCERTIFY" in flags:
                file_certified = False
            elif "CERTIFY" in flags and file_certified is None:
                file_certified = True
            if "CW" in flags:
                ccw = False
            elif "CCW" in flags:
                ccw = True
            if "INVERTNEXT" in flags:
                invert_next = True
            continue
        if kind in ("1", "2", "3", "4", "5") and file_certified is None:
            file_certified = False   # geometry before any CERTIFY: not certified
        if kind == "1" and len(tok) >= 15:
            c = int(tok[1]) if tok[1].lstrip("-").isdigit() else 16
            c = color if c in (16, 24) else c
            v = _parse_floats(tok[2:14])
            lt = np.array(v[0:3])
            lM = np.array(v[3:12]).reshape(3, 3)
            sub = " ".join(tok[14:])
            nM = M @ lM
            nt = M @ lt + t
            sub_surface = surface
            sub_prim = prim
            m = PRIM_RE.match(sub.replace("/", "\\"))
            if m and prim is None:
                sub_prim = out.n_prims
                out.n_prims += 1
                if (hires is not None and sub_prim not in hires and m.group(1) is None
                        and lib.find("48\\" + sub) is not None):
                    sub = "48\\" + sub
                    m = PRIM_RE.match(sub)
            if m:
                sub_surface = _register_primitive(m, nM, nt, out) or surface
            sub_invert = invert ^ invert_next ^ (np.linalg.det(lM) < 0)
            invert_next = False
            _walk(lib, sub, nM, nt, c, out, sub_surface, path, depth + 1, hires, sub_prim,
                  sub_invert, certified and bool(file_certified), src)
        elif kind in ("3", "4"):
            n = int(kind)
            if len(tok) < 2 + 3 * n:
                continue
            c = int(tok[1]) if tok[1].lstrip("-").isdigit() else 16
            c = color if c in (16, 24) else c
            pts = np.array(_parse_floats(tok[2:2 + 3 * n])).reshape(n, 3)
            pts = pts @ M.T + t
            known = certified and bool(file_certified)
            if known and (ccw == invert):
                pts = pts[::-1].copy()   # clockwise seen from the front: make it CCW
            out.polygons.append(Polygon(pts, surface, c, prim, known, src))
        elif kind in ("2", "5") and len(tok) >= 8:
            pts = np.array(_parse_floats(tok[2:8])).reshape(2, 3) @ M.T + t
            (out.lines if kind == "2" else out.cond_lines).append(pts)


def _register_primitive(m, M, t, out):
    res, num, den, typ = m.group(1), int(m.group(2)), int(m.group(3)), m.group(4).lower()
    seg = int(res) if res else 16
    circles = []
    surface = None
    if typ.startswith("cyli") or typ == "cylo":
        circles = [(0.0, 1.0), (1.0, 1.0)]
    elif typ in ("disc", "ndis", "edge"):
        circles = [(0.0, 1.0)]
    elif typ.startswith("ring") or typ.startswith("rin"):
        k = int(m.group(5) or m.group(6))
        circles = [(0.0, float(k)), (0.0, float(k + 1))]
    elif typ.startswith("con"):
        k = int(m.group(7))
        circles = [(0.0, float(k + 1)), (1.0, float(k))]
    for y, r in circles:
        fr = _circle_frame(M, t, y, r)
        if fr is None:
            return None
        center, n, rad, xd = fr
        out.circles.append(Circle(center, n, rad, seg))
    # curved surface tag (only when the axis is perpendicular to the circle plane)
    if typ.startswith("cyli") or typ == "cylo" or typ.startswith("con"):
        fr = _circle_frame(M, t, 0.0, 1.0)
        ey = M[:, 1]
        ly = np.linalg.norm(ey)
        if fr is None or ly < 1e-9:
            return None
        center, n, rad1, xd = fr
        if abs(abs(np.dot(ey / ly, n)) - 1) > 1e-4:
            return None  # sheared / sloped cylinder: keep it faceted
        axis = ey / ly
        if typ.startswith("con"):
            k = int(m.group(7))
            scale = np.linalg.norm(M[:, 0])
            # radius (k+1)*scale at base, k*scale at height ly
            surface = ("cone", center, axis, (k + 1) * scale, k * scale, ly, xd)
        else:
            surface = ("cyl", center, axis, rad1, xd)
    return surface
