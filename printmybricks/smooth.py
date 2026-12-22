"""Print-ready smoothing: crease-aware subdivision of the LDraw mesh.

This does what you would do by hand in Blender (quad mesh, Subdivision Surface
modifier, crease the edges that must stay sharp), but it picks the creases from
the part itself. LDraw authors already mark every edge:

* type 2 lines are hard edges (brick corners, rims, the edge of a stud), so they
  become creases and stay sharp;
* type 5 conditional lines are edges of a curved surface that should look smooth,
  so they are smoothed;
* an edge with neither line is smoothed if it is nearly flat, and creased if it
  folds by more than ``fold_deg`` (a few parts are missing their lines);
* open edges and edges shared by more than two faces always stay sharp.

Flat faces bounded by creases stay exactly flat, and straight creases stay straight,
so bricks keep their shape while sculpted parts (helmets, heads, hair) become round.
"""
from collections import defaultdict

import numpy as np

from .builder import LDU_MM
from .builder import VertexPool
from .closing import close_cage
from .credits import ATTRIBUTION, ATTRIBUTION_SHORT
from .declutter import declutter
from .meshexport import quad_mesh, _edges, _orient

FOLLOW_MIN_DEG = 3.0  # an edge matched to a line only approximately must fold this much
SNAP = 0.05       # LDU: how far a mesh vertex may sit from an LDraw line and still be on it


def _on_lines(P, lines, tol=SNAP):
    """For each vertex, the set of line indices it lies on."""
    cell = 4.0
    grid = defaultdict(list)
    for i, p in enumerate(P):
        grid[tuple(np.floor(p / cell).astype(int))].append(i)
    on = defaultdict(set)
    for li, (a, b) in enumerate(lines):
        d = b - a
        L2 = float(np.dot(d, d))
        if L2 < 1e-12:
            continue
        lo = np.floor((np.minimum(a, b) - tol) / cell).astype(int)
        hi = np.floor((np.maximum(a, b) + tol) / cell).astype(int)
        for x in range(lo[0], hi[0] + 1):
            for y in range(lo[1], hi[1] + 1):
                for z in range(lo[2], hi[2] + 1):
                    for vi in grid.get((x, y, z), ()):
                        t = np.dot(P[vi] - a, d) / L2
                        if -1e-6 <= t <= 1 + 1e-6 and np.linalg.norm(a + t * d - P[vi]) <= tol:
                            on[vi].add(li)
    return on


class _LineIndex:
    """Distance from points to the nearest of a set of LDraw line segments."""
    CELL = 4.0

    def __init__(self, lines, pad=1.0):
        self.A = np.array([a for a, b in lines]).reshape(-1, 3)
        self.B = np.array([b for a, b in lines]).reshape(-1, 3)
        self.grid = defaultdict(list)
        for li in range(len(self.A)):
            lo = np.floor((np.minimum(self.A[li], self.B[li]) - pad) / self.CELL).astype(int)
            hi = np.floor((np.maximum(self.A[li], self.B[li]) + pad) / self.CELL).astype(int)
            for x in range(lo[0], hi[0] + 1):
                for y in range(lo[1], hi[1] + 1):
                    for z in range(lo[2], hi[2] + 1):
                        self.grid[(x, y, z)].append(li)

    def dist(self, p):
        cand = self.grid.get(tuple(np.floor(p / self.CELL).astype(int)))
        if not cand:
            return np.inf
        a, b = self.A[cand], self.B[cand]
        d = b - a
        t = np.clip(np.einsum("ij,ij->i", p - a, d) / (np.einsum("ij,ij->i", d, d) + 1e-18), 0, 1)
        return float(np.min(np.linalg.norm(a + t[:, None] * d - p, axis=1)))


def _follows(index, pa, pb):
    """Does the mesh edge pa-pb run along the lines in index?

    The mesh and its lines don't always use the same circle resolution (a 16-segment
    hole with a 48-segment edge line), so the edge's points only have to lie close to
    the lines: within SNAP at the ends, and within 6% of the edge length in between
    (a 16-segment chord bulges 5% of its length away from the 48-segment circle)."""
    L = float(np.linalg.norm(pb - pa))
    tol = min(max(SNAP, 0.06 * L), 0.5)
    if index.dist(pa) > SNAP or index.dist(pb) > SNAP:
        return False
    return all(index.dist(pa + t * (pb - pa)) <= tol for t in (0.25, 0.5, 0.75))


def _face_normal(P, f):
    pts = P[list(f)]
    n = np.zeros(3)
    for k in range(len(pts)):                       # Newell's method, works for quads
        a, b = pts[k], pts[(k + 1) % len(pts)]
        n += np.cross(a, b)
    ln = np.linalg.norm(n)
    return n / ln if ln > 1e-12 else n


def find_creases(P, faces, flat, fold_deg=40.0, follow_min_deg=None):
    """Edges (a, b) with a < b that should stay sharp."""
    hard = _on_lines(P, flat.lines)
    soft = _on_lines(P, flat.cond_lines)
    hard_index = _LineIndex(flat.lines)
    hard_near = {i for i in range(len(P)) if hard_index.dist(P[i]) <= SNAP} if flat.lines else set()
    edge_faces = defaultdict(list)
    for fi, f in enumerate(faces):
        for e in _edges(f):
            edge_faces[e].append(fi)
    cos_fold = np.cos(np.radians(fold_deg))
    # an edge that only runs close to a line (not along it) must also fold: a flat
    # diagonal between two hard edges can pass near both lines (a coarse rim with a
    # finer edge line), and creasing it pins the rim's points as corners
    cos_follow = np.cos(np.radians(FOLLOW_MIN_DEG if follow_min_deg is None else follow_min_deg))
    normals = {}
    creases = set()
    for e, fs in edge_faces.items():
        a, b = e
        if len(fs) != 2:
            creases.add(e)                          # open or non-manifold: always sharp
            continue
        if hard.get(a, set()) & hard.get(b, set()):
            creases.add(e)
            continue
        for fi in fs:
            if fi not in normals:
                normals[fi] = _face_normal(P, faces[fi])
        if (a in hard_near and b in hard_near and _follows(hard_index, P[a], P[b])
                and np.dot(normals[fs[0]], normals[fs[1]]) < cos_follow):
            creases.add(e)
            continue
        if soft.get(a, set()) & soft.get(b, set()):
            continue
        if np.dot(normals[fs[0]], normals[fs[1]]) < cos_fold:
            creases.add(e)
    return creases


FLAT_DEG = 0.25   # neighbouring faces closer to coplanar than this count as one flat face
CORNER_DEG = 40.0  # a crease that turns more than this at a vertex keeps a sharp corner there
TIP_DEG = 30.0    # two creases meeting at a sharper angle than this: a step fading out
MAX_TRIANGLES = 600_000   # fewer subdivision levels for big parts, to keep files manageable


def flat_creases(P, faces, creases):
    """Edges inside flat faces, to crease for Blender.

    Blender's Subdivision Surface has no flat-face rule: it slides points sideways
    inside a flat face that is split into long thin pieces, until it folds over (a
    brick's bottom rim spills into the hollow underneath). Creasing the edges between
    coplanar faces keeps those faces exactly as they are. Only flat patches bounded by
    creases count: a flat patch that blends smoothly into a curved surface (the plate
    around a helmet's side hole) must bend with it, or the crease shows as a line."""
    edge_faces = defaultdict(list)
    for fi, f in enumerate(faces):
        for e in _edges(tuple(f)):
            edge_faces[e].append(fi)
    normals = [_face_normal(P, f) for f in faces]
    cos_flat = np.cos(np.radians(FLAT_DEG))
    parent = list(range(len(faces)))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    coplanar, curved = [], []
    for e, fs in edge_faces.items():
        if len(fs) != 2 or e in creases:
            continue
        if np.dot(normals[fs[0]], normals[fs[1]]) > cos_flat:
            coplanar.append((e, fs))
            ra, rb = find(fs[0]), find(fs[1])
            if ra != rb:
                parent[ra] = rb
        else:
            curved.append(fs)
    soft = {find(fi) for fs in curved for fi in fs}
    return {e for e, fs in coplanar if find(fs[0]) not in soft}


def cage_mesh(flat, fold_deg=40.0):
    """The all-quad LDraw mesh and its creases (flat faces included):
    (points, faces, creases), LDU, LDraw frame. Used for the quad OBJ."""
    P, faces = quad_mesh(flat)
    creases = find_creases(P, faces, flat, fold_deg)
    return P, faces, creases | flat_creases(P, faces, creases)


def blender_cage(flat, fold_deg=40.0):
    """The cage for Blender's own subdivision (USD): LDraw's triangles after one step of
    our Loop subdivision, with creases (flat faces included).

    Blender subdividing LDraw's raw mesh leaves bumps on round surfaces (fans of long
    triangles, see loop_subdivide). One Loop step first evens them out, so the
    Subdivision Surface modifier then gives nearly the same surface as the smooth STL,
    while the mesh stays light enough to edit (4 triangles per LDraw triangle)."""
    V, T, C, _ = loop_subdivide(*triangle_cage(flat, fold_deg), tips=True)
    return V * flat.print_scale, T, C | flat_creases(V, T, C)


def triangle_cage(flat, fold_deg=40.0, follow_min_deg=None):
    """LDraw's own triangles (quads cut along their shorter diagonal), consistently
    oriented, with the gaps closed (see closing.py), and their creases."""
    pool, faces, votes = VertexPool(), [], []
    for poly in flat.polygons:
        idx = []
        for p in poly.pts:
            i = pool.add(p)
            if not idx or idx[-1] != i:
                idx.append(i)
        if len(idx) > 1 and idx[0] == idx[-1]:
            idx.pop()
        if len(set(idx)) == len(idx) >= 3:
            faces.append(tuple(idx))
            votes.append(1 if poly.bfc else 0)
    P = np.array(pool.pts)
    tris = []
    for f in _orient(P, faces, votes):
        if len(f) == 3:
            tris.append(f)
        else:
            a, b, c, d = f
            if np.linalg.norm(P[a] - P[c]) <= np.linalg.norm(P[b] - P[d]):
                tris += [(a, b, c), (a, c, d)]
            else:
                tris += [(a, b, d), (b, c, d)]
    # close LDraw's gaps (studs standing on uncut faces, slits) so the smooth
    # mesh is watertight and printable
    P, T, _ = close_cage(P, tris)
    # what closing couldn't close (a printed part's pattern can leave the surface in
    # pieces that don't quite meet, e.g. dish 3961ps0): a fan over each open loop, as
    # for the fast mesh, so the smooth mesh is watertight too
    from .solidify import _fan_open
    P, T = _fan_open(P, [tuple(t) for t in np.asarray(T).tolist()])
    T = np.asarray(T)
    # drop the points that add no shape (a printed part's pattern cuts, see declutter.py)
    P, T = declutter(P, T, _on_lines(P, flat.lines))
    C = find_creases(P, [tuple(t) for t in T.tolist()], flat, fold_deg, follow_min_deg)
    return P, flip_edges(P, T, C), C


def flip_edges(P, T, creases, max_deg=25.0, rounds=20):
    """Delaunay edge flips on smooth edges, to even out LDraw's long thin fans.

    LDraw fills curved areas with fans of long, thin triangles. Loop subdivision
    follows the triangle layout, so long fans show up as streaks and dents. An
    edge is flipped when the two angles opposite it add up to more than 180
    degrees (the Delaunay rule), it is not a crease, and both triangles before and
    after the flip are within max_deg of each other, so the shape barely changes."""
    T = [list(map(int, t)) for t in T]
    cs = np.cos(np.radians(max_deg))

    def nrm(t):
        n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
        ln = np.linalg.norm(n)
        return n / ln if ln > 0 else n

    for _ in range(rounds):
        E = defaultdict(list)
        for i, t in enumerate(T):
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                E[(min(a, b), max(a, b))].append((i, t[(k + 2) % 3]))
        # the two tests every edge needs, for all candidate edges at once (a face
        # flipped in this round is skipped for the rest of it, so these stay valid)
        cand = [(a, b, i, c, j, d) for (a, b), f in E.items()
                if len(f) == 2 and (a, b) not in creases
                for (i, c), (j, d) in [f] if c != d]
        if not cand:
            break
        A = np.array(cand)
        TA = np.array(T)
        FN = np.cross(P[TA[:, 1]] - P[TA[:, 0]], P[TA[:, 2]] - P[TA[:, 0]])
        ln = np.linalg.norm(FN, axis=1)
        FN /= np.where(ln > 0, ln, 1)[:, None]
        smooth_ok = np.einsum("ij,ij->i", FN[A[:, 2]], FN[A[:, 4]]) >= cs
        opp = _angles(P, A[:, 3], A[:, 0], A[:, 1]) + _angles(P, A[:, 5], A[:, 0], A[:, 1])
        flips, used, made = 0, set(), set()
        for a, b, i, c, j, d in A[smooth_ok & (opp > np.pi + 1e-3)].tolist():
            cd = (min(c, d), max(c, d))
            if i in used or j in used or cd in E or cd in made:
                continue
            n1, n2 = FN[i], FN[j]
            k = T[i].index(a)
            if T[i][(k + 1) % 3] == b:
                ti, tj = [a, d, c], [b, c, d]
            else:
                ti, tj = [b, d, c], [a, c, d]
            m1, m2 = nrm(ti), nrm(tj)
            if min(m1 @ n1, m2 @ n1, m1 @ n2, m2 @ n2, m1 @ m2) < cs:
                continue
            T[i], T[j] = ti, tj
            used |= {i, j}
            made.add(cd)        # two flips in one round must not make the same edge
            flips += 1
        if not flips:
            break
    return np.array(T)


def _angles(P, o, x, y):
    """Angles at points o of the triangles (o, x, y), for arrays of indices."""
    u, v = P[x] - P[o], P[y] - P[o]
    cos = np.einsum("ij,ij->i", u, v) / (np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1))
    return np.arccos(np.clip(cos, -1, 1))


def _soft_faces(nt, E, ce, cf, flat, curved_edge):
    """Faces in flat patches that blend into a curved surface through a smooth edge.

    A flat patch bounded by creases is a real flat face (a brick side) and must stay
    flat. A flat patch with a smooth edge on its border (the flat square around a
    helmet's side hole, which LDraw blends into the dome with conditional lines) is
    part of the curved surface: keeping it flat would leave a visible kink."""
    parent = list(range(nt))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    # the two faces of each flat edge
    order = np.argsort(ce, kind="stable")
    sc, sf = ce[order], cf[order]
    starts = np.searchsorted(sc, np.arange(len(E)))
    for e in np.nonzero(flat)[0]:
        a, b = find(sf[starts[e]]), find(sf[starts[e] + 1])
        if a != b:
            parent[a] = b
    root = np.array([find(i) for i in range(nt)])
    soft_root = np.zeros(nt, dtype=bool)
    for e in np.nonzero(curved_edge)[0]:
        soft_root[root[sf[starts[e]]]] = True
        soft_root[root[sf[starts[e] + 1]]] = True
    return soft_root[root]


def loop_subdivide(V, T, creases, soft=None, tips=False):
    """One step of Loop subdivision with sharp creases. T: (n, 3) triangles.

    Loop subdivision works on LDraw's triangles directly. Catmull-Clark needs quads, and
    pairing LDraw's long, fan-shaped triangles into quads leaves an uneven mesh that
    subdivides into visible dents (the top of a helmet).

    Two extra rules keep mechanical shapes exact:
    * an edge between coplanar faces is split at its middle, and a vertex whose faces all
      lie in one plane stays put, so flat faces stay flat and don't fold (a brick's bottom
      rim is made of long thin trapezoids). This only holds for flat patches bounded by
      creases; one that blends smoothly into a curved surface is smoothed with it;
    * a vertex on a crease stays put where the crease runs straight on, or turns by more
      than CORNER_DEG (a real corner); otherwise it follows the crease as a smooth curve.

    soft: per triangle, part of a flat patch that blends into a curved surface (found on
    the first step when None, then passed on to the children).
    tips: where two creases run together at less than TIP_DEG (a raised plate or step
    that fades out into a dome), the tip moves onto the surface (along its normal only)
    instead of staying put as a corner, so the step blends into the dome instead of
    poking out of it.

    Returns (V, T, creases, soft) one level finer."""
    V = np.asarray(V, dtype=float)
    T = np.asarray(T)
    nv, nt = len(V), len(T)
    cv, cn, co = T.ravel(), np.roll(T, -1, axis=1).ravel(), np.roll(T, -2, axis=1).ravel()
    cf = np.repeat(np.arange(nt), 3)
    E, ce = np.unique(np.sort(np.stack([cv, cn], axis=1), axis=1), axis=0, return_inverse=True)
    ce = ce.ravel()
    ne = len(E)
    count = np.bincount(ce, minlength=ne)
    sharp = np.zeros(ne, dtype=bool)
    if creases:
        ck = np.array(sorted(creases), dtype=np.int64)
        sharp = np.isin(E[:, 0].astype(np.int64) * (nv + 1) + E[:, 1], ck[:, 0] * (nv + 1) + ck[:, 1])
    sharp |= count != 2

    FN = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    FN /= np.linalg.norm(FN, axis=1)[:, None] + 1e-12
    en = np.zeros((ne, 3))
    np.add.at(en, ce, FN[cf])
    flat = ~sharp & (np.linalg.norm(en, axis=1) > 2 * np.cos(np.radians(FLAT_DEG)))
    if soft is None:                      # first step: find flat patches that blend into curves
        soft = _soft_faces(nt, E, ce, cf, flat, ~sharp & ~flat)
    soft_edge = np.zeros(len(E), dtype=bool)
    np.logical_or.at(soft_edge, ce, soft[cf])
    flat &= ~soft_edge

    # edge points
    opposite = np.zeros((ne, 3))
    np.add.at(opposite, ce, V[co])
    mid = (V[E[:, 0]] + V[E[:, 1]]) / 2
    EP = np.where((sharp | flat)[:, None], mid, 0.75 * mid + opposite / 8)

    # vertex points
    nsharp = np.bincount(E[sharp].ravel(), minlength=nv)
    n = np.maximum(np.bincount(E.ravel(), minlength=nv), 1).astype(float)
    ring = np.zeros((nv, 3))
    np.add.at(ring, E[:, 0], V[E[:, 1]])
    np.add.at(ring, E[:, 1], V[E[:, 0]])
    beta = (5 / 8 - (3 / 8 + np.cos(2 * np.pi / n) / 4) ** 2) / n
    smooth = (1 - n * beta)[:, None] * V + beta[:, None] * ring
    se = E[sharp]
    sring = np.zeros((nv, 3))
    np.add.at(sring, se[:, 0], V[se[:, 1]])
    np.add.at(sring, se[:, 1], V[se[:, 0]])
    crease_pt = (6 * V + sring) / 8
    stay = np.zeros(nv, dtype=bool)
    tip = np.zeros(nv, dtype=bool)
    two = np.nonzero(nsharp == 2)[0]
    if len(two):
        D = np.zeros((nv, 2, 3))
        k = np.zeros(nv, dtype=int)
        for a, b in ((se[:, 0], se[:, 1]), (se[:, 1], se[:, 0])):
            for i, j in zip(a.tolist(), b.tolist()):
                if nsharp[i] == 2 and k[i] < 2:
                    D[i, k[i]] = V[j] - V[i]
                    k[i] += 1
        u, w = D[two, 0], D[two, 1]
        cosang = np.einsum("ij,ij->i", u, w) / (np.linalg.norm(u, axis=1) * np.linalg.norm(w, axis=1) + 1e-12)
        stay[two] = (cosang < -np.cos(np.radians(FLAT_DEG))) | (cosang > -np.cos(np.radians(CORNER_DEG)))
        tip[two] = cosang > np.cos(np.radians(TIP_DEG))
    curved = np.bincount(E[~(sharp | flat)].ravel(), minlength=nv) > 0      # has a smooth edge
    NV = np.where(((nsharp < 2) & curved)[:, None], smooth, V)
    NV = np.where(((nsharp == 2) & ~stay)[:, None], crease_pt, NV)          # 3+ sharp edges: corner
    if tips:
        # only sideways onto the surface: a tip that slid along its creases would drag
        # them with it (the narrow end of a raised band would bulge)
        ti = np.nonzero(tip & curved)[0]
        if len(ti):
            VN = np.zeros((nv, 3))
            for k in range(3):
                np.add.at(VN, T[:, k], FN)
            N = VN[ti] / (np.linalg.norm(VN[ti], axis=1)[:, None] + 1e-12)
            NV[ti] = V[ti] + N * np.einsum("ij,ij->i", smooth[ti] - V[ti], N)[:, None]

    # each triangle becomes four
    e = nv + ce.reshape(nt, 3)                   # e[:, k] is the point on edge (T[k], T[k+1])
    a, b, c = T[:, 0], T[:, 1], T[:, 2]
    NT = np.concatenate([np.stack([a, e[:, 0], e[:, 2]], 1), np.stack([b, e[:, 1], e[:, 0]], 1),
                         np.stack([c, e[:, 2], e[:, 1]], 1), e])
    cs = np.nonzero(sharp & (count == 2))[0]     # real creases (open edges stay open anyway)
    m = nv + cs
    NC = set()
    for end in (E[cs, 0], E[cs, 1]):
        NC |= set(zip(np.minimum(end, m).tolist(), np.maximum(end, m).tolist()))
    return np.concatenate([NV, EP]), NT, NC, np.tile(soft, 4)


def smooth_mesh(flat, levels=3, cage=None):
    """LDraw's triangles, Loop-subdivided with creases. Returns (V (LDU, LDraw frame), T).
    cage: a list that gets LDraw's own triangles (V, T) appended."""
    V, T, C = triangle_cage(flat)
    if cage is not None:
        cage.append((V, T))
    while levels > 1 and len(T) * 4 ** levels > MAX_TRIANGLES:
        levels -= 1
    soft = None
    for _ in range(levels):
        V, T, C, soft = loop_subdivide(V, T, C, soft, tips=True)
    return V, T, levels


def mirror_smooth(V, T, cage=None):
    """Make a mirror-symmetric smooth mesh exactly symmetric: keep the half on one side
    of the mirror plane and mirror it onto the other (most LEGO parts are symmetric,
    but LDraw often triangulates the two sides differently, so after smoothing they
    differ slightly). Returns (V, T, axis name "x"/"y" in the STEP frame, or None).

    cage: LDraw's own triangles (V, T) the smooth mesh was made from. Symmetry is then
    judged on them, the part's real shape: two sides triangulated differently can
    smooth out a few tenths of a mm apart, which is no reason not to mirror."""
    from .curved import mirror_axis, half_mesh
    P = _to_mm_zup(V)
    axis = mirror_axis(*((_to_mm_zup(cage[0]), cage[1]) if cage is not None else (P, T)))
    if axis is None:
        return V, T, None
    Vh, Th, _, _ = half_mesh(P, T, set(), axis)
    n = len(Vh)
    M = Vh.copy()
    M[:, axis] *= -1
    on = Vh[:, axis] == 0.0                     # vertices on the plane are shared
    idx = np.where(on, np.arange(n), n + np.arange(n))
    T2 = np.concatenate([Th, idx[Th][:, [0, 2, 1]]])
    P2 = np.concatenate([Vh, M])
    used = np.unique(T2)
    remap = -np.ones(len(P2), dtype=int)
    remap[used] = np.arange(len(used))
    P2 = P2[used]
    # back to LDU in the LDraw frame (inverse of _to_mm_zup)
    V2 = np.stack([P2[:, 0], -P2[:, 2], P2[:, 1]], axis=1) / LDU_MM
    return V2, remap[T2], "xy"[axis]


def write_smooth(flat, base, name="part", levels=3, mirror=True, keep=None):
    """Write <base>-smooth.stl (mm, Z up like the STEP) and <base>-smooth.obj (mm, Y up).

    mirror: make symmetric parts exactly symmetric (see mirror_smooth).
    Returns (stats, preview) where preview is an indexed triangle mesh in mm, Z up."""
    cage = []
    V, T, levels = smooth_mesh(flat, levels, cage)
    axis = None
    if mirror:
        V, T, axis = mirror_smooth(V, T, cage[0])
    V = V * flat.print_scale                         # print scale (clearance.py)
    if keep is not None:                             # the caller wants the mesh too
        keep.append((V, T))
    write_smooth_stl(V, T, base + "-smooth.stl", name)
    write_smooth_obj(V, T, base + "-smooth.obj", name)
    preview = {"position": np.round(_to_mm_zup(V), 3).ravel().tolist(), "index": T.ravel().tolist()}
    return {"levels": levels, "triangles": len(T), "mirrored": axis}, preview


def _to_mm_yup(V):
    return np.stack([V[:, 0], -V[:, 1], -V[:, 2]], axis=1) * LDU_MM


def _to_mm_zup(V):
    return np.stack([V[:, 0], V[:, 2], -V[:, 1]], axis=1) * LDU_MM


def write_smooth_obj(V, T, path, name="part"):
    V = _to_mm_yup(V)
    with open(path, "w") as f:
        f.write(f"# {name}: smoothed by PrintMyBricks ({len(T)} triangles)\n# {ATTRIBUTION}\n"
                f"# units: mm, Y up\no {name}\n")
        f.write("".join(f"v {x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in V))
        f.write("".join(f"f {a + 1} {b + 1} {c + 1}\n" for a, b, c in T))


def write_smooth_stl(V, T, path, name="part"):
    """Binary STL in mm, Z up (same frame as the STEP/STL of the CAD conversion)."""
    V = _to_mm_zup(V)
    T = np.asarray(T)
    tri = V[T]
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
    rec = np.zeros(len(T), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
    rec["n"], rec["v"] = n, tri
    with open(path, "wb") as f:
        f.write(f"{name} - {ATTRIBUTION_SHORT}".encode()[:80].ljust(80, b" "))
        f.write(np.uint32(len(T)).tobytes())
        f.write(rec.tobytes())


def write_usd(cage, path, name="part"):
    """USD (text) of a cage mesh (see blender_cage) with its creases and Catmull-Clark subdivision set.

    Unlike OBJ, USD stores creases and the subdivision scheme, so Blender's own USD
    import (File > Import > Universal Scene Description) can bring the part in with
    the hard edges creased, without the add-on. mm, Z up."""
    P, faces, creases = cage
    V = _to_mm_zup(P)
    prim = "".join(c if c.isalnum() or c == "_" else "_" for c in name)
    prim = prim if prim and not prim[0].isdigit() else "part_" + prim

    def arr(vals):
        return "[" + ", ".join(vals) + "]"

    cr = sorted(creases)
    with open(path, "w") as f:
        # the numbers are mm, but metersPerUnit = 1 makes 1 mm one Blender unit, the same
        # size as Blender's OBJ import (0.001 made Blender scale the part down 1000x)
        f.write(f'#usda 1.0\n(\n    defaultPrim = "{prim}"\n    metersPerUnit = 1\n'
                f'    upAxis = "Z"\n    doc = "{name}: {ATTRIBUTION}"\n)\n\n')
        f.write(f'def Xform "{prim}"\n{{\n    def Mesh "{prim}_mesh"\n    {{\n')
        f.write('        uniform token subdivisionScheme = "catmullClark"\n')
        f.write('        uniform token interpolateBoundary = "edgeAndCorner"\n')
        f.write('        uniform token orientation = "rightHanded"\n')
        f.write("        int[] faceVertexCounts = " + arr(str(len(fc)) for fc in faces) + "\n")
        f.write("        int[] faceVertexIndices = " + arr(str(i) for fc in faces for i in fc) + "\n")
        f.write("        point3f[] points = " + arr(f"({x:.4f}, {y:.4f}, {z:.4f})" for x, y, z in V) + "\n")
        if cr:
            f.write("        int[] creaseIndices = " + arr(f"{a}, {b}" for a, b in cr) + "\n")
            f.write("        int[] creaseLengths = " + arr("2" for _ in cr) + "\n")
            # 10 is "infinitely sharp" in OpenSubdiv terms, crease 1.0 in Blender
            f.write("        float[] creaseSharpnesses = " + arr("10" for _ in cr) + "\n")
        f.write("    }\n}\n")
    return {"faces": len(faces), "creases": len(cr)}
