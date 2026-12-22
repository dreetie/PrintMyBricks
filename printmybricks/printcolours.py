"""Printed patterns (decorations) as colours on the print mesh, for multicolour printers.

LDraw draws a print (minifig face, torso, the Millennium Falcon on dish 3961ps0) as
extra polygons in fixed colours that lie on the part's surface. STL has no colour, so
the pattern goes out as a 3MF where the surface is *painted*, the way the slicers'
own multi-material painting stores it:

* a smooth or STEP mesh is cut along the print's outlines (cut()): new points on
  its triangles where colours meet, so a straight print edge stays straight. The
  surface itself doesn't move and stays closed;
* LDraw's own (closed) mesh already has its triangles along the outlines, so each
  of its triangles just gets the colour at its middle (colour_triangles()).
Either way every triangle has one colour, looked up on the nearest LDraw polygon
facing the same way.

The 3MF carries the paint three ways, so most slicers read it:
* `paint_color` on each triangle (Orca Slicer, Bambu Studio, Snapmaker Orca),
* `slic3rpe:mmu_segmentation` (PrusaSlicer), the same code,
* a 3MF colour group per filament: the object's own colour (Orca and Bambu set the
  object's filament from it) and the triangle's colour (`pid`/`p1`, other software).
The code of a painted triangle is the slicers' TriangleSelector bit stream: per
triangle 2 bits number of split sides, then either 2 bits special side + the
children (last child first) or 2 bits state (4 more bits from state 3 up), written
as hex digits last nibble first. State n = filament n (0 = the object's own).
Painting split triangles in that code (one colour per piece) was tried first, but
its pieces can only follow the slicers' split pattern: edges came out in steps.
"""
import numpy as np

SUB_EDGE = 0.6       # LDU: reference triangles are cut to at most this edge length
NEIGHBOURS = 12      # candidate reference pieces per lookup
FOLD_GAP = 0.3       # LDU: a triangle this close to LDraw's surface lies on it (see _folded)
BASE = None          # colour of the part itself (LDraw colour 16, the placement's colour)


def neck_mark(poly):
    """LDraw draws a black mark on the front of a torso's neck, on plain torsos too: a
    bit of cylinder of radius 6 round the neck, 4 to 12 LDU above the body. It isn't
    part of the pattern, and a head on the torso hides it: it keeps the part's colour."""
    if poly.color != 0 or not poly.surface or poly.surface[0] != "cyl":
        return False
    p = np.asarray(poly.pts, float)
    r = np.hypot(p[:, 0], p[:, 2])
    return bool(np.allclose(r, 6, atol=0.1) and np.allclose((p[:, 1].min(), p[:, 1].max()), (-12, -4), atol=0.1)
                and p[:, 2].max() < 0)


def print_colours(flat):
    """The LDraw colour codes printed on a flattened part, most area first ([] = none)."""
    area = {}
    for poly in flat.polygons:
        if len(poly.pts) < 3 or poly.color in (16, 24) or neck_mark(poly):
            continue
        p = np.asarray(poly.pts, float)
        a = sum(np.linalg.norm(np.cross(p[k] - p[0], p[k + 1] - p[0])) for k in range(1, len(p) - 1))
        area[poly.color] = area.get(poly.color, 0.0) + a
    return sorted(area, key=lambda c: -area[c])


class Reference:
    """LDraw's coloured surface (LDU, LDraw frame), cut into small pieces for lookups."""

    def __init__(self, flat):
        from scipy.spatial import cKDTree
        tris, cols, bfc = [], [], []
        for poly in flat.polygons:
            p = poly.pts
            if len(p) < 3:
                continue
            col = BASE if poly.color in (16, 24) or neck_mark(poly) else poly.color
            for k in range(1, len(p) - 1):
                tris.append((p[0], p[k], p[k + 1]))
                cols.append(col)
                bfc.append(bool(poly.bfc))
        T = np.asarray(tris, float).reshape(-1, 3, 3)
        cols = np.array(cols, dtype=object)
        bfc = np.array(bfc)
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.linalg.norm(n, axis=1)
        ok = ln > 1e-9
        T, cols, bfc, n = T[ok], cols[ok], bfc[ok], n[ok] / ln[ok, None]
        # cut big triangles so that the nearest piece centre is a good first guess
        self.pieces, owner = _cut_all(T, SUB_EDGE)
        self.colour = cols[owner]
        self.normal = n[owner]
        self.bfc = bfc[owner]
        self.tree = cKDTree(self.pieces.mean(axis=1))
        self.colours = [c for c in dict.fromkeys(cols.tolist()) if c is not BASE]
        # colours as small ints (BASE = -1) for fast comparisons
        self.code = np.array([-1 if c is BASE else c for c in self.colour.tolist()], int)

    def lookup(self, pts, normals):
        """Colour at each point (n x 3, LDU) of a surface facing `normals`."""
        return np.array([BASE if c == -1 else int(c) for c in self.lookup_codes(pts, normals)],
                        dtype=object)

    def lookup_codes(self, pts, normals):
        """lookup() as colour codes (-1 = BASE), the fast way for many points."""
        if not len(pts):
            return np.zeros(0, np.int64)
        k = min(NEIGHBOURS, len(self.pieces))
        _, idx = self.tree.query(pts, k=k, workers=-1)
        idx = idx.reshape(len(pts), k)
        cand = self.code[idx]
        out = cand[:, 0].copy()
        # most points are well inside one colour: every candidate has it
        hard = np.where((cand != cand[:, :1]).any(axis=1))[0]
        for s in range(0, len(hard), 20000):               # in chunks: bounded memory
            h = hard[s:s + 20000]
            ix = idx[h]
            d = _point_triangle_distance(pts[h, None, :], self.pieces[ix])
            dots = np.einsum("nkj,nj->nk", self.normal[ix], normals[h])
            # a piece facing away is the other side of a thin wall: only as a last resort
            away = np.where(self.bfc[ix], dots < -0.2, False)
            score = d + 0.5 * (1 - np.abs(dots)) + 1000.0 * away
            out[h] = self.code[ix[np.arange(len(h)), score.argmin(axis=1)]]
        return out


def _cut_all(T, edge, rounds=8):
    """Split triangles T (n, 3, 3) by midpoints until no edge is longer than `edge`.
    Returns the pieces and the index of the triangle each came from."""
    owner = np.arange(len(T))
    done_p, done_o = [], []
    for _ in range(rounds):
        e = np.max([np.linalg.norm(T[:, k] - T[:, (k + 1) % 3], axis=1) for k in range(3)], axis=0)
        ok = e <= edge
        done_p.append(T[ok])
        done_o.append(owner[ok])
        T, owner = T[~ok], owner[~ok]
        if not len(T):
            break
        a, b, c = T[:, 0], T[:, 1], T[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        T = np.concatenate([np.stack(x, 1) for x in ((a, ab, ca), (ab, b, bc), (bc, c, ca), (ab, bc, ca))])
        owner = np.tile(owner, 4)
    done_p.append(T)
    done_o.append(owner)
    return np.concatenate(done_p), np.concatenate(done_o)


def _point_triangle_distance(p, T):
    """Distance from points p (..., 3) to triangles T (..., 3, 3), broadcast."""
    a, b, c = T[..., 0, :], T[..., 1, :], T[..., 2, :]
    ab, ac, ap = b - a, c - a, p - a
    n = np.cross(ab, ac)
    nn = (n * n).sum(-1) + 1e-18
    v = (np.cross(ap, ac) * n).sum(-1) / nn
    w = (np.cross(ab, ap) * n).sum(-1) / nn
    inside = (v >= 0) & (w >= 0) & (v + w <= 1)
    d_plane = np.abs((ap * n).sum(-1)) / np.sqrt(nn)

    def seg(x, y):
        d = y - x
        t = np.clip(((p - x) * d).sum(-1) / ((d * d).sum(-1) + 1e-18), 0, 1)
        return np.linalg.norm(p - (x + t[..., None] * d), axis=-1)

    d_edge = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    return np.where(inside, d_plane, d_edge)


# ------------------------------------------------------------------ painting
def _folded(ref, tri, nrm):
    """Triangles that face the wrong way: smoothing can fold a thin strip of surface
    over, and such a strip, lying right on LDraw's surface but facing the other way,
    would get the colour of the far side of the part (a streak across a print). A
    triangle counts as folded when a print right at it faces the other way and
    nothing facing its way is close. Only prints: LDraw parts also have hidden inner
    faces, and away from a print the colour is the part's own anyway."""
    g = tri.mean(axis=1)
    k = min(2 * NEIGHBOURS, len(ref.pieces))
    _, idx = ref.tree.query(g, k=k)
    idx = idx.reshape(len(g), k)
    d = _point_triangle_distance(g[:, None, :], ref.pieces[idx])
    dots = np.einsum("nkj,nj->nk", ref.normal[idx], nrm)
    away = (dots < -0.5) & (ref.code[idx] != -1)          # a print facing the other way
    d_same = np.where(dots > 0.5, d, np.inf).min(axis=1)
    d_away = np.where(away, d, np.inf).min(axis=1)
    return (d_away < FOLD_GAP) & (d_same > d_away + 1.0)


def used_colours(paint_list):
    """The print colours (not BASE) used in a paint list."""
    seen = set()

    def walk(node):
        if isinstance(node, tuple):
            for k in node:
                walk(k)
        elif node is not BASE:
            seen.add(node)

    for node in paint_list:
        walk(node)
    return seen


def is_painted(paint_list):
    return any(node is not BASE for node in paint_list)


# ------------------------------------------------------------------ slicer code
def _bits(node, state_of, bits):
    if isinstance(node, tuple):
        bits += [1, 1, 0, 0]                 # 3 split sides, special side 0
        for k in (3, 2, 1, 0):               # children last first
            _bits(node[k], state_of, bits)
        return
    n = state_of(node)
    bits += [0, 0]
    if n < 3:
        bits += [n & 1, (n >> 1) & 1]
        return
    bits += [1, 1]
    n -= 3
    while n >= 15:
        bits += [1, 1, 1, 1]
        n -= 15
    bits += [(n >> i) & 1 for i in range(4)]


def encode(node, state_of):
    """The slicers' paint code of one triangle; '' for an unpainted one (state 0)."""
    bits = []
    _bits(node, state_of, bits)
    if not any(bits):
        return ""
    digits = []
    for i in range(0, len(bits), 4):
        v = bits[i] | bits[i + 1] << 1 | bits[i + 2] << 2 | bits[i + 3] << 3
        digits.append("0123456789ABCDEF"[v])
    return "".join(reversed(digits))


def expand(V, T, paint):
    """The paint as plain triangles, for a preview: (points n x 3 x 3, colour of each).
    A split triangle gives its pieces, cut the same way the slicer cuts them."""
    V = np.asarray(V, float)
    tris, cols = [], []

    def walk(a, b, c, node):
        if not isinstance(node, tuple):
            tris.append((a, b, c))
            cols.append(node)
            return
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        walk(a, ab, ca, node[0])
        walk(ab, b, bc, node[1])
        walk(bc, c, ca, node[2])
        walk(ab, bc, ca, node[3])

    for (i, j, k), node in zip(T, paint):
        walk(V[i], V[j], V[k], node)
    return np.asarray(tris).reshape(-1, 3, 3), cols


def leaf_colour(node):
    """One colour for a triangle (for formats without split paint): the most common
    one over its pieces, by area."""
    area = {}

    def walk(n, w):
        if isinstance(n, tuple):
            for k in n:
                walk(k, w / 4)
        else:
            area[n] = area.get(n, 0.0) + w

    walk(node, 1.0)
    return max(area, key=area.get)


# ------------------------------------------------------------------ cutting
CUT_EDGE = 0.3       # LDU: mesh triangles where colours meet are split down to this size
CUT_LEVELS = 3       # at most this many splits per triangle


def cut(ref, V, T, flip=False):
    """The mesh (V LDU in the part's LDraw frame, T) cut along the print's outlines.
    Returns (V2, T2, colours): the same surface (new points lie on its triangles,
    nothing moves), still closed, with one colour per triangle (BASE or an LDraw code).
    Painting a triangle in parts (the slicers' split code) can only follow the slicers' split pattern,
    so a straight print edge came out in small steps; cut triangles follow the edge.
    Where colours meet, triangles are first split (without T-junctions) down to
    CUT_EDGE, so a thin line has corners in it; then each corner gets the colour at
    its place, each edge between two colours a point on the border (found by
    halving), and each triangle is cut there.
    flip: the triangles face inward."""
    V = np.asarray(V, float)
    T = np.asarray(T, np.int64)
    if ref is None or not ref.colours:
        return V, T, [BASE] * len(T)
    sign = -1.0 if flip else 1.0
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * sign
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    sign = np.where(_folded(ref, tri, n), -sign, sign)      # per triangle; pieces inherit it
    for _ in range(CUT_LEVELS):
        tri = V[T]
        edge = np.max([np.linalg.norm(tri[:, k] - tri[:, (k + 1) % 3], axis=1) for k in range(3)], axis=0)
        mixed = _mixed(ref, V, T, _normals(V, T, sign)) & (edge > CUT_EDGE)
        if not mixed.any():
            break
        V, T, parent = _refine(V, T, mixed)
        sign = sign[parent]
    vn = _vertex_normals(V, T, _normals(V, T, sign))
    code = ref.lookup_codes(V, vn)
    return _split_by_colour(ref, V, T, vn, code)


def _vertex_normals(V, T, nrm):
    vn = np.zeros_like(V)
    for k in range(3):
        np.add.at(vn, T[:, k], nrm)
    return vn / (np.linalg.norm(vn, axis=1)[:, None] + 1e-12)


def _mixed(ref, V, T, nrm, samples=5):
    """Triangles with more than one colour on them, by the colour at points along every
    edge (a line crossing the triangle crosses its edges) and at the middle."""
    vn = _vertex_normals(V, T, nrm)
    E, te = _edges(T)
    n = vn[E[:, 0]] + vn[E[:, 1]]
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    t = np.linspace(0, 1, samples)
    pts = V[E[:, 0], None] + t[None, :, None] * (V[E[:, 1]] - V[E[:, 0]])[:, None]
    c = ref.lookup_codes(pts.reshape(-1, 3), np.repeat(n, samples, axis=0)).reshape(-1, samples)
    edge_mixed = (c != c[:, :1]).any(axis=1)
    corner = c[:, 0]                                  # colour at each edge's first end
    middle = ref.lookup_codes(V[T].mean(axis=1), nrm)
    return edge_mixed[te].any(axis=1) | (middle != corner[te[:, 0]])


def _colour_of(code):
    return BASE if code == -1 else int(code)


def _normals(V, T, sign):
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]) * np.asarray(sign)[:, None]
    return n / (np.linalg.norm(n, axis=1)[:, None] + 1e-12)


def _edges(T):
    """Unique edges of T and, per triangle, the index of its edges (v0v1, v1v2, v2v0)."""
    e = np.sort(np.stack([T, np.roll(T, -1, axis=1)], axis=2).reshape(-1, 2), axis=1)
    E, inv = np.unique(e, axis=0, return_inverse=True)
    return E, inv.reshape(-1, 3)


def _refine(V, T, mark):
    """Split the marked triangles in four, and their neighbours so that no T-junction is
    left: a triangle with two split sides gets its third split too, one with a single
    split side is halved. Returns (V, T, the old triangle each new one comes from)."""
    E, te = _edges(T)
    split = np.zeros(len(E), bool)
    split[te[mark].ravel()] = True
    while True:                                   # two split sides: split the third
        n = split[te].sum(axis=1)
        more = n == 2
        if not more.any():
            break
        split[te[more].ravel()] = True
    mid = np.full(len(E), -1)
    idx = np.where(split)[0]
    mid[idx] = len(V) + np.arange(len(idx))
    V = np.concatenate([V, (V[E[idx, 0]] + V[E[idx, 1]]) / 2])
    n = split[te].sum(axis=1)
    out, parent = [T[n == 0]], [np.where(n == 0)[0]]
    four = np.where(n == 3)[0]
    a, b, c = T[four].T
    mab, mbc, mca = (mid[te[four, k]] for k in range(3))
    out += [np.c_[a, mab, mca], np.c_[mab, b, mbc], np.c_[mca, mbc, c], np.c_[mab, mbc, mca]]
    parent += [four] * 4
    one = np.where(n == 1)[0]
    for k in range(3):                            # halve: the split side k is (v_k, v_k+1)
        s = one[split[te[one, k]]]
        if len(s):
            p, q, r = T[s, k], T[s, (k + 1) % 3], T[s, (k + 2) % 3]
            m = mid[te[s, k]]
            out += [np.c_[p, m, r], np.c_[m, q, r]]
            parent += [s, s]
    return V, np.concatenate(out), np.concatenate(parent)


def _split_by_colour(ref, V, T, vn, code, steps=10):
    E, te = _edges(T)
    cross = np.where(code[E[:, 0]] != code[E[:, 1]])[0]
    # the border point on each two-coloured edge, by halving: lo keeps the first end's colour
    a, b = V[E[cross, 0]], V[E[cross, 1]]
    n = vn[E[cross, 0]] + vn[E[cross, 1]]
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    first = code[E[cross, 0]]
    lo, hi = np.zeros(len(cross)), np.ones(len(cross))
    for _ in range(steps):
        t = (lo + hi) / 2
        same = ref.lookup_codes(a + t[:, None] * (b - a), n) == first
        lo = np.where(same, t, lo)
        hi = np.where(same, hi, t)
    t = (lo + hi) / 2
    point = np.full(len(E), -1)
    point[cross] = len(V) + np.arange(len(cross))
    V = np.concatenate([V, a + t[:, None] * (b - a)])
    tc = code[T]
    kind = (tc[:, 0] != tc[:, 1]).astype(int) + (tc[:, 1] != tc[:, 2]) + (tc[:, 2] != tc[:, 0])
    tris, cols = [T[kind == 0]], [tc[kind == 0, 0]]
    # two colours: the odd corner k is cut off; the rest is a quad of two triangles
    two = np.where(kind == 2)[0]
    for k in range(3):
        s = two[(tc[two, k] != tc[two, (k + 1) % 3]) & (tc[two, k] != tc[two, (k + 2) % 3])]
        if not len(s):
            continue
        o, p, q = T[s, k], T[s, (k + 1) % 3], T[s, (k + 2) % 3]    # o odd, then in order
        po = point[te[s, k]]                                       # on edge o-p
        qo = point[te[s, (k + 2) % 3]]                             # on edge q-o
        tris += [np.c_[o, po, qo], np.c_[po, p, q], np.c_[po, q, qo]]
        cols += [tc[s, k], tc[s, (k + 1) % 3], tc[s, (k + 1) % 3]]
    # three colours: each corner's part meets the others in the middle
    three = np.where(kind == 3)[0]
    if len(three):
        m = len(V) + np.arange(len(three))
        V = np.concatenate([V, V[T[three]].mean(axis=1)])
        for k in range(3):
            c = T[three, k]
            after = point[te[three, k]]                 # on edge v_k - v_k+1
            before = point[te[three, (k + 2) % 3]]      # on edge v_k-1 - v_k
            tris += [np.c_[c, after, m], np.c_[c, m, before]]
            cols += [tc[three, k], tc[three, k]]
    T2 = np.concatenate(tris)
    return V, T2, [_colour_of(c) for c in np.concatenate(cols)]


def colour_triangles(ref, V, T):
    """One colour per triangle of a mesh whose triangles already follow the print's
    outlines (LDraw's own mesh): the colour at each triangle's middle."""
    V = np.asarray(V, float)
    T = np.asarray(T, np.int64)
    if ref is None or not ref.colours:
        return [BASE] * len(T)
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    n[_folded(ref, tri, n)] *= -1
    return list(ref.lookup(tri.mean(axis=1), n))
