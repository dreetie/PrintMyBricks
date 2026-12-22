"""Smooth STEP: the smooth (subdivided) part as a CAD solid made of real curved surfaces.

The smooth STL is a dense triangle mesh. A CAD tool wants a few clean surfaces instead,
the way a designer would model the part: a helmet is a dome, side plates, a visor rim,
each one smooth surface, meeting at sharp edges. This module rebuilds that:

1. Smooth the LDraw mesh as for the smooth STL (Loop subdivision, LDraw's hard edges
   kept as creases, flat faces kept flat). See smooth.py.
2. Cut the mesh into regions along the creases. Each region is one smooth piece of
   surface (a flat brick side, a curved dome, a stud's side).
3. Fit each region with one surface: a plane where it is flat, otherwise one bicubic
   B-spline (NURBS) surface fitted to the smooth mesh. A region that one surface can't
   follow closely enough is cut in two by a plane and each half is fitted on its own
   (those cuts are the only seams that are not LDraw edges).
4. Fit each crease (and cut) between two regions with one curve: a line, a circle arc
   or a B-spline curve. Neighbouring faces share that curve, so the solid is watertight.
5. Trim each surface by its boundary curves, sew the faces and make the solid.

All coordinates here are mm, Z up (the CAD frame of the STEP export).
"""
import time
from collections import defaultdict

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.interpolate import BSpline

from .smooth import triangle_cage, loop_subdivide, _to_mm_zup

FIT_TOL = 0.02       # mm: how far a fitted surface may stray from the smooth mesh
PLANE_TOL = 0.002    # mm: a region this flat becomes a plane
CURVE_TOL = 0.003    # mm: for lines, arcs and B-spline curves along the creases
MAX_POLES = 60       # control points per direction of one surface, before cutting it in two
MAX_DEPTH = 10       # how often a region may be cut in two
CORNER_DEG = 35.0    # a boundary that turns more than this at a vertex gets a corner there
DEBUG = False
SMOOTH = 1e-5        # bending energy of the control net against the distance to the data
POLES_PER_POINT = 1.0  # control points per mesh vertex at most (edge middles are data too)
OVERLAP_WEIGHT = 0.5
OVERLAP = 0.0        # mm: strip of the neighbouring piece fitted along with a piece, across cuts (off: made fits worse)
MIRROR_BAND = 1.0    # mm: strip across the mirror plane used to keep the two halves smooth
DART_RADIUS = 0.5    # mm around a crease end or tip where the fit may smooth over
DART_WEIGHT = 0.2
CYL_TOL = FIT_TOL    # mm: a region this close to a circular cylinder becomes one
CYL_MAX_RADIUS = 50.0
STEP_CHECK = 1       # also check the faces after a STEP write and re-read
DART_FAIR = 1.0      # mm around a crease end where the smooth mesh is faired first
DART_MAX = 0.1       # mm: a crease end whose fairing would move the surface more is a real shape, left alone
TIP_DEG = 30.0       # two creases meeting at a sharper angle than this end there too
MAX_FIT_TRIANGLES = 150_000   # smooth mesh size the surfaces are fitted to
MIN_PIECE = 20       # triangles: smallest piece a cut may leave
MIN_CUT_TRIS = 60    # smaller regions are not cut further (their pieces would be crumbs)
BORDER_WEIGHT = 50.0
FOLD_DEG = 60.0      # a smooth edge that folds more than this is a crease after all
TINY_FACE = 0.5      # mm²: a face this small that CAD rejects is written as flat facets
PEAK_TOL = 0.1      # mm: a few points (sharp corner tips) may be this far off


# --------------------------------------------------------------------------- mesh

class CutMesh:
    """A triangle mesh with a set of boundary edges (creases and cuts) that can be cut by planes."""

    def __init__(self, V, T, boundary):
        self.V = [np.asarray(p, dtype=float) for p in V]
        self.T = [list(map(int, t)) for t in T]
        self.B = {(min(a, b), max(a, b)) for a, b in boundary}
        self.owner = [-1] * len(self.T)      # region of each triangle
        self.parent = {}                     # vertex added by a cut -> (a, b, t) on edge a-b
        self.seams = set()                   # boundary edges made by cuts (not creases)
        self.edge_tris = defaultdict(set)
        for i, t in enumerate(self.T):
            for e in self._tri_edges(t):
                self.edge_tris[e].add(i)

    @staticmethod
    def _tri_edges(t):
        a, b, c = t
        return [(min(a, b), max(a, b)), (min(b, c), max(b, c)), (min(c, a), max(c, a))]

    def points(self):
        return np.array(self.V)

    def split_edge(self, e, p, t=0.5):
        """Insert point p (at t along e) on edge e; every triangle on e becomes two."""
        a, b = e
        m = len(self.V)
        self.V.append(np.asarray(p, dtype=float))
        self.parent[m] = (a, b, t)
        new = []
        for ti in list(self.edge_tris[e]):
            t = self.T[ti]
            k = next(k for k in range(3) if {t[k], t[(k + 1) % 3]} == {a, b})
            x, y, z = t[k], t[(k + 1) % 3], t[(k + 2) % 3]
            for f in self._tri_edges(t):
                self.edge_tris[f].discard(ti)
            self.T[ti] = [x, m, z]
            self.T.append([m, y, z])
            self.owner.append(self.owner[ti])
            nj = len(self.T) - 1
            for i in (ti, nj):
                for f in self._tri_edges(self.T[i]):
                    self.edge_tris[f].add(i)
            new.append((ti, nj))
        del self.edge_tris[e]
        if e in self.B:
            self.B.discard(e)
            self.B |= {(min(a, m), max(a, m)), (min(m, b), max(m, b))}
        if e in self.seams:
            self.seams.discard(e)
            self.seams |= {(min(a, m), max(a, m)), (min(m, b), max(m, b))}
        return m, new

    def cut(self, tris, n, d, snap=1e-4):
        """Cut the triangles `tris` by the plane n.x = d. Returns the triangles now covering
        them (each entirely on one side), with neighbours outside split to match."""
        tris = set(tris)
        P = self.points()
        s = P @ n - d
        s[np.abs(s) < snap] = 0.0
        todo = set()
        for ti in tris:
            for e in self._tri_edges(self.T[ti]):
                if s[e[0]] * s[e[1]] < 0:
                    todo.add(e)
        for e in sorted(todo):
            a, b = e
            t = s[a] / (s[a] - s[b])
            m, new = self.split_edge(e, P[a] + t * (P[b] - P[a]), t)
            s = np.append(s, 0.0)
            for old, nj in new:
                if old in tris:
                    tris.add(nj)
        # the cut itself: edges between triangles of the region on different sides
        side = {}
        for ti in tris:
            v = s[self.T[ti]]
            side[ti] = 1 if v.sum() > 0 else -1
        for ti in tris:
            for e in self._tri_edges(self.T[ti]):
                if s[e[0]] == 0 and s[e[1]] == 0:
                    other = [tj for tj in self.edge_tris[e] if tj != ti]
                    if other and other[0] in tris and side[other[0]] != side[ti]:
                        self.B.add(e)
                        self.seams.add(e)
        return tris

    def components(self, tris):
        """Split a set of triangles into pieces connected across non-boundary edges."""
        tris = set(tris)
        seen, out = set(), []
        for t0 in tris:
            if t0 in seen:
                continue
            comp, stack = [], [t0]
            seen.add(t0)
            while stack:
                ti = stack.pop()
                comp.append(ti)
                for e in self._tri_edges(self.T[ti]):
                    if e in self.B:
                        continue
                    nb = self.edge_tris[e]
                    if len(nb) != 2:
                        continue
                    for tj in nb:
                        if tj != ti and tj in tris and tj not in seen:
                            seen.add(tj)
                            stack.append(tj)
            out.append(sorted(comp))
        return out


# --------------------------------------------------------------------------- surfaces

def _plane_fit(X):
    c = X.mean(axis=0)
    _, s, vt = np.linalg.svd(X - c, full_matrices=False)
    n = vt[2]
    return c, n, float(np.max(np.abs((X - c) @ n)))


def _lscm(X, T):
    """Least squares conformal map of a triangle patch to the plane. Returns uv or None."""
    nv, nt = len(X), len(T)
    if nt == 0:
        return None
    p0, p1, p2 = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    e1 = p1 - p0
    nrm = np.cross(e1, p2 - p0)
    area2 = np.linalg.norm(nrm, axis=1)
    ok = area2 > 1e-14
    ex = e1 / (np.linalg.norm(e1, axis=1)[:, None] + 1e-30)
    ey = np.cross(nrm / (area2[:, None] + 1e-30), ex)
    # local 2D coordinates of the three corners
    loc = np.zeros((nt, 3, 2))
    for k, p in enumerate((p0, p1, p2)):
        loc[:, k, 0] = np.einsum("ij,ij->i", p - p0, ex)
        loc[:, k, 1] = np.einsum("ij,ij->i", p - p0, ey)
    rows, cols, vr, vi = [], [], [], []
    w = 1.0 / np.sqrt(np.maximum(area2, 1e-14))
    for k in range(3):
        a, b = (k + 1) % 3, (k + 2) % 3
        wr = (loc[:, b, 0] - loc[:, a, 0]) * w
        wi = (loc[:, b, 1] - loc[:, a, 1]) * w
        rows.append(np.arange(nt)[ok])
        cols.append(T[ok, k])
        vr.append(wr[ok])
        vi.append(wi[ok])
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    vr, vi = np.concatenate(vr), np.concatenate(vi)
    Mr = sp.csr_matrix((vr, (rows, cols)), shape=(nt, nv))
    Mi = sp.csr_matrix((vi, (rows, cols)), shape=(nt, nv))
    # pin the two vertices farthest apart (approximately)
    i0 = int(np.argmax(np.linalg.norm(X - X.mean(0), axis=1)))
    i1 = int(np.argmax(np.linalg.norm(X - X[i0], axis=1)))
    if i0 == i1:
        return None
    # unknowns [u; v]; residual Re = Mr u - Mi v, Im = Mi u + Mr v
    A = sp.vstack([sp.hstack([Mr, -Mi]), sp.hstack([Mi, Mr])]).tocsc()
    fixed = np.array([i0, i1, nv + i0, nv + i1])
    d = float(np.linalg.norm(X[i1] - X[i0]))
    fval = np.array([0.0, d, 0.0, 0.0])
    free = np.setdiff1d(np.arange(2 * nv), fixed)
    Af, Ap = A[:, free], A[:, fixed]
    rhs = -Ap @ fval
    N = (Af.T @ Af).tocsc()
    try:
        sol = spla.spsolve(N + 1e-12 * sp.identity(N.shape[0]), Af.T @ rhs)
    except Exception:
        return None
    x = np.zeros(2 * nv)
    x[free], x[fixed] = sol, fval
    uv = np.stack([x[:nv], x[nv:]], axis=1)
    if not np.all(np.isfinite(uv)):
        return None
    return uv


def _signed_areas(uv, T):
    a, b, c = uv[T[:, 0]], uv[T[:, 1]], uv[T[:, 2]]
    return (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])


def _knots(n, k=3):
    inner = np.linspace(0, 1, n - k + 1)
    return np.concatenate([[0.0] * k, inner, [1.0] * k])


def _diff2(n):
    return sp.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))


class BSplineFit:
    """A bicubic B-spline surface fitted to points over a [0,1]^2 parameter domain.

    After a first least squares fit, each point's parameters are moved to the closest
    point of the surface and the surface is fitted again (parameter correction), so the
    error measured is the real distance to the surface, not a parametrisation artefact."""

    def __init__(self, uv, X, nu, nv, smooth=None, corrections=2, weight=None):
        smooth = SMOOTH if smooth is None else smooth
        self.w = np.ones(len(X)) if weight is None else weight
        self.nu, self.nv = nu, nv
        self.tu, self.tv = _knots(nu), _knots(nv)
        Du = sp.kron(_diff2(nu), sp.identity(nv))
        Dv = sp.kron(sp.identity(nu), _diff2(nv))
        R = sp.vstack([Du, Dv]).tocsr()
        # bending energy of the control net keeps the surface calm where there is no data
        self.RtR = (smooth * len(X) / (nu * nv)) * (R.T @ R) + 1e-10 * sp.identity(nu * nv)
        self.uv = np.clip(uv, 0, 1)
        self._solve(X)
        for _ in range(corrections):
            self.uv = self._closest(X)
            self._solve(X)

    def design(self, uv):
        Bu = BSpline.design_matrix(np.clip(uv[:, 0], 0, 1), self.tu, 3).tocsr()
        Bv = BSpline.design_matrix(np.clip(uv[:, 1], 0, 1), self.tv, 3).tocsr()
        return self._kron_rows(Bu, Bv)

    def _solve(self, X):
        A = self.design(self.uv)
        Aw = sp.diags(self.w) @ A
        solve = spla.factorized((Aw.T @ A + self.RtR).tocsc())
        rhs = Aw.T @ X
        self.P = np.stack([solve(np.ascontiguousarray(rhs[:, j])) for j in range(3)], axis=1)
        self.err = np.linalg.norm(A @ self.P - X, axis=1)

    def value(self, uv):
        return self.design(uv) @ self.P

    def _closest(self, X, steps=2, h=1e-4):
        uv = self.uv.copy()
        for _ in range(steps):
            S = self.value(uv)
            Su = (self.value(uv + [h, 0]) - self.value(uv - [h, 0])) / (2 * h)
            Sv = (self.value(uv + [0, h]) - self.value(uv - [0, h])) / (2 * h)
            r = X - S
            a, b, c = (np.einsum("ij,ij->i", Su, Su), np.einsum("ij,ij->i", Su, Sv),
                       np.einsum("ij,ij->i", Sv, Sv))
            ru, rv = np.einsum("ij,ij->i", Su, r), np.einsum("ij,ij->i", Sv, r)
            det = a * c - b * b
            ok = det > 1e-18
            du = np.where(ok, (c * ru - b * rv) / np.where(ok, det, 1), 0)
            dv = np.where(ok, (a * rv - b * ru) / np.where(ok, det, 1), 0)
            step = np.stack([du, dv], axis=1)
            # small steps only: points slide along the surface, they don't jump across it
            lim = 0.02
            nrm = np.linalg.norm(step, axis=1)
            step *= np.minimum(1, lim / (nrm + 1e-30))[:, None]
            uv = np.clip(uv + step, 0, 1)
        return uv

    @staticmethod
    def _kron_rows(Bu, Bv):
        n = Bu.shape[0]
        nv = Bv.shape[1]
        Bu, Bv = Bu.tocoo(), Bv.tocoo()
        # vectorised: both matrices have 4 entries per row (cubic)
        ur = np.argsort(Bu.row, kind="stable")
        vr = np.argsort(Bv.row, kind="stable")
        uc, uv_ = Bu.col[ur].reshape(n, -1), Bu.data[ur].reshape(n, -1)
        vc, vv = Bv.col[vr].reshape(n, -1), Bv.data[vr].reshape(n, -1)
        cols = (uc[:, :, None] * nv + vc[:, None, :]).reshape(n, -1)
        vals = (uv_[:, :, None] * vv[:, None, :]).reshape(n, -1)
        rows = np.repeat(np.arange(n), cols.shape[1])
        return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(n, Bu.shape[1] * nv))

    def poles(self):
        return self.P.reshape(self.nu, self.nv, 3)


def _region_frame(uv):
    """Rotate and scale uv into [0,1]^2 (tight box) with a small margin."""
    c = uv.mean(axis=0)
    _, _, vt = np.linalg.svd(uv - c, full_matrices=False)
    if np.linalg.det(vt) < 0:          # a rotation, not a mirror: keeps the surface facing out
        vt[1] *= -1
    q = (uv - c) @ vt.T
    lo, hi = q.min(axis=0), q.max(axis=0)
    span = np.maximum(hi - lo, 1e-9)
    lo, span = lo - 0.02 * span, span * 1.04
    return (q - lo) / span, span


def _error(err, border=None):
    """Fit error for the decisions: the 98th percentile inside, unless a peak is way off,
    and the largest error on the border. A smooth surface can't follow the very tip of
    a crease that ends in the middle of a surface; cutting that out would chop the
    region into crumbs for a tiny gain. On the border the surface has to meet its
    neighbours' edges closely, or CAD tools can't trim it."""
    p = float(np.percentile(err, 98))
    mx = float(err.max())
    e = mx if mx > PEAK_TOL else p
    if border is not None and border.any():
        e = max(e, float(err[border].max()))
    return e


class Cylinder:
    """A region that is part of a circular cylinder (studs, stud holes, axle holes).
    ax: (origin, axis, x direction) of the cylinder's frame; the y direction is
    flipped when the region faces the axis, so the surface normal points out of the
    material like the triangles do. uv(): (angle, height) of points."""

    def __init__(self, c, a, x, r, inward):
        self.c, self.a, self.x, self.r = c, a, x, r
        self.y = np.cross(a, x) * (-1 if inward else 1)
        self.inward = inward

    def uv(self, X):
        d = X - self.c
        u = np.arctan2(d @ self.y, d @ self.x) % (2 * np.pi)
        return np.stack([u, d @ self.a], axis=1)


def _fit_cylinder(X, T):
    """Cylinder through the points, or None: the axis is the direction all the
    triangle normals are square to, the radius a circle fit across it."""
    FN = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    A = np.linalg.norm(FN, axis=1)
    ok = A > 1e-12
    if ok.sum() < 6:
        return None
    N = FN[ok] / A[ok, None]
    w, vec = np.linalg.eigh((N * A[ok, None]).T @ N)
    a = vec[:, 0]
    if w[0] > 0.02 * w[2] or w[1] < 0.05 * w[2]:
        return None                       # normals not all square to one direction, or too flat
    x0 = np.cross(a, [1.0, 0, 0] if abs(a[0]) < 0.9 else [0, 1.0, 0])
    x0 /= np.linalg.norm(x0)
    y0 = np.cross(a, x0)
    p = np.stack([X @ x0, X @ y0], axis=1)
    M = np.column_stack([2 * p, np.ones(len(p))])
    sol, *_ = np.linalg.lstsq(M, (p ** 2).sum(1), rcond=None)
    ctr = sol[:2]
    r = np.sqrt(sol[2] + ctr @ ctr)
    if not np.isfinite(r) or r > CYL_MAX_RADIUS:
        return None
    c = ctr[0] * x0 + ctr[1] * y0
    radial = p - ctr
    err = np.abs(np.linalg.norm(radial, axis=1) - r)
    # the angles the region covers must not go all the way round (one face, one seam-free
    # patch); point the seam at the middle of the gap
    ang = np.sort(np.arctan2(radial[:, 1], radial[:, 0]))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    k = int(np.argmax(gaps))
    if gaps[k] < np.radians(10):
        return None
    mid = ang[k] + gaps[k] / 2
    x = np.cos(mid) * x0 + np.sin(mid) * y0
    # facing the axis? Then the angle runs the other way, so that the triangles run
    # counter-clockwise in the parameters (the surface normal points the way they face)
    cyl = Cylinder(c, a, x, r, False)
    if _signed_areas(cyl.uv(X), T).sum() < 0:
        cyl = Cylinder(c, a, x, r, True)
    return cyl, float(err.max())


def fit_region(X, T, weight=None, ignore=None, cylinder=True):
    """Fit one surface to a region (vertex positions X, local triangles T).

    ignore: vertices that guide the fit but are left out of the error (the mirrored
    strip across the symmetry plane, see Segmenter).

    Returns ("plane", (origin, normal)), ("cylinder", Cylinder), ("bspline", BSplineFit)
    or (None, reason)."""
    if weight is None:
        weight = np.ones(len(X))
    if ignore is None:
        ignore = np.zeros(len(X), dtype=bool)
    c, n, dev = _plane_fit(X)
    if dev <= PLANE_TOL:
        return "plane", (c, n), dev
    cyl = _fit_cylinder(X, T) if cylinder else None
    if cyl is not None and cyl[1] <= CYL_TOL:
        return "cylinder", cyl[0], cyl[1]
    uv = _lscm(X, T)
    if uv is None:
        return None, "no flattening", np.inf
    ar = _signed_areas(uv, T)
    if ar.sum() < 0:
        uv[:, 1] *= -1
        ar = -ar
    if -ar[ar < 0].sum() > 0.01 * ar.sum():
        return None, "folds when flattened", np.inf
    uvn, span = _region_frame(uv)
    aspect = span[0] / span[1]
    # the middles of the mesh edges are data too: the trim curves run straight in the
    # parameters between two border vertices, so the surface must follow the mesh there
    nvx = len(X)
    E, cnt = np.unique(np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1),
                       axis=0, return_counts=True)
    X = np.concatenate([X, (X[E[:, 0]] + X[E[:, 1]]) / 2])
    uvn = np.concatenate([uvn, (uvn[E[:, 0]] + uvn[E[:, 1]]) / 2])
    weight = np.concatenate([weight, np.where(cnt == 1, BORDER_WEIGHT,
                                              np.minimum(1.0, np.minimum(weight[E[:, 0]], weight[E[:, 1]])))])
    border = weight > 1
    ignore = np.concatenate([ignore, ignore[E[:, 0]] | ignore[E[:, 1]]]) & ~border
    keep = ~ignore
    best = None
    for base in (6, 9, 13, 18, 24, 32, 44, MAX_POLES):
        nu = int(np.clip(round(base * np.sqrt(aspect)), 4, MAX_POLES))
        nv = int(np.clip(round(base / np.sqrt(aspect)), 4, MAX_POLES))
        if best is not None and nu * nv > nvx * POLES_PER_POINT:
            break           # more control points than the data can pin down: wiggles
        fit = BSplineFit(uvn, X, nu, nv, weight=weight)
        e = _error(fit.err[keep], border[keep])
        if best is None or e < best[1]:
            best = (fit, e)
        if e <= FIT_TOL:
            break
    fit, e = best
    if np.any(_signed_areas(fit.uv, T) <= 0):     # parameter correction folded a triangle over
        fit = BSplineFit(uvn, X, fit.nu, fit.nv, corrections=0, weight=weight)
        e = _error(fit.err[keep], border[keep])
    return "bspline", fit, e


def _merge_crumbs(mesh, comps, min_area=0.01, min_width=0.005):
    """Join tiny or needle-thin regions (mm², mm) to the neighbour they share the
    longest border with. They appear where creases meet at a sharp tip; on their own
    they would become faces too small for a CAD kernel to trim cleanly."""
    P = mesh.points()
    for _ in range(50):
        comp_of = {}
        for ci, c in enumerate(comps):
            for ti in c:
                comp_of[ti] = ci
        changed, touched = False, set()
        for ci, c in enumerate(comps):
            if ci in touched:
                continue
            Ta = np.array([mesh.T[t] for t in c])
            area = 0.5 * np.linalg.norm(np.cross(P[Ta[:, 1]] - P[Ta[:, 0]], P[Ta[:, 2]] - P[Ta[:, 0]]), axis=1).sum()
            shared = defaultdict(float)
            perim = 0.0
            for ti in c:
                for e in mesh._tri_edges(mesh.T[ti]):
                    for tj in mesh.edge_tris[e]:
                        if tj != ti and comp_of.get(tj, ci) != ci:
                            L = float(np.linalg.norm(P[e[0]] - P[e[1]]))
                            shared[comp_of[tj]] += L
                            perim += L
            if not shared or (area >= min_area and 2 * area / max(perim, 1e-12) >= min_width):
                continue
            target = max(shared, key=shared.get)
            if target in touched:
                continue
            touched |= {ci, target}
            for ti in c:
                for e in mesh._tri_edges(mesh.T[ti]):
                    if any(comp_of.get(tj) == target for tj in mesh.edge_tris[e]) and len(mesh.edge_tris[e]) == 2:
                        mesh.B.discard(e)
            changed = True
        if not changed:
            return comps
        comps = mesh.components(range(len(mesh.T)))
    return comps


SPIKE_WIDTH = 0.03   # mm: a region's tip thinner than this is given to its neighbour


def _trim_spikes(mesh, rounds=50):
    """Give the thin tips of regions to the neighbouring region.

    Where two creases meet at a very sharp angle, the region between them ends in a
    needle a few hundredths of a mm wide. Its two sides are almost on top of each
    other, which CAD kernels read as a trim loop crossing itself. A triangle with two
    border edges and a width below SPIKE_WIDTH is moved across one of them (the
    border then runs along its third edge), until no such tips are left."""
    P = mesh.points()
    for _ in range(rounds):
        moved = 0
        for ti, t in enumerate(mesh.T):
            es = mesh._tri_edges(t)
            inb = [e for e in es if e in mesh.B and len(mesh.edge_tris[e]) == 2]
            free = [e for e in es if e not in mesh.B]
            if len(inb) != 2 or len(free) != 1:
                continue
            x = P[t]
            L = max(np.linalg.norm(x[k] - x[(k + 1) % 3]) for k in range(3))
            area2 = np.linalg.norm(np.cross(x[1] - x[0], x[2] - x[0]))
            if area2 / max(L, 1e-12) >= SPIKE_WIDTH:
                continue
            # across the longer border edge, the triangle joins that neighbour
            e_in = max(inb, key=lambda e: np.linalg.norm(P[e[0]] - P[e[1]]))
            mesh.B.discard(e_in)
            mesh.B.add(free[0])
            moved += 1
        if not moved:
            return


def _join_coplanar(mesh):
    """Drop the creases between flat regions that lie in one plane: they are one face.

    Such creases are LDraw lines across a flat face, or the border of the thin slivers
    that close the gap where a 48-segment round wall meets a 16-segment flat disc
    (the ceiling of a stud hole). Left alone, the slivers would be given to the round
    wall next to them, which then is no longer a true cylinder."""
    comps = mesh.components(range(len(mesh.T)))
    P = mesh.points()
    comp_of, plane = {}, {}
    for ci, c in enumerate(comps):
        for ti in c:
            comp_of[ti] = ci
        X = P[np.unique(np.array([mesh.T[t] for t in c]))]
        if len(X) >= 3:
            ctr, n, err = _plane_fit(X)
            if err <= PLANE_TOL:
                plane[ci] = (ctr, n)
    for e in list(mesh.B):
        ts = mesh.edge_tris[e]
        if len(ts) != 2:
            continue
        a, b = (comp_of[t] for t in ts)
        if a == b or a not in plane or b not in plane:
            continue
        (ca, na), (cb, nb) = plane[a], plane[b]
        if abs(na @ nb) > 1 - 1e-6 and abs((cb - ca) @ na) <= PLANE_TOL:
            mesh.B.discard(e)


class Segmenter:
    """Cuts the smooth mesh into regions and fits each (see the module doc).

    Every piece of the mesh has an id in mesh.owner, so that triangles split by a later
    cut (along a piece's border) stay with their piece."""

    def __init__(self, V, T, creases, log=print, axis=None, ridge=frozenset(), darts=()):
        self.log = log
        self.axis, self.ridge = axis, ridge     # mirror plane (half_mesh) and creases on it
        mesh = self.mesh = CutMesh(V, T, creases)
        # open and non-manifold edges are boundaries too, and so are sharp folds the
        # subdivision left without a crease (thin slivers where LDraw's gaps were closed)
        P = mesh.points()
        Ta = np.array(mesh.T)
        FN = np.cross(P[Ta[:, 1]] - P[Ta[:, 0]], P[Ta[:, 2]] - P[Ta[:, 0]])
        FN /= np.linalg.norm(FN, axis=1)[:, None] + 1e-30
        cos_fold = np.cos(np.radians(FOLD_DEG))
        for e, ts in mesh.edge_tris.items():
            if len(ts) != 2:
                mesh.B.add(e)
            else:
                a, b = ts
                if FN[a] @ FN[b] < cos_fold:
                    mesh.B.add(e)
        _join_coplanar(mesh)
        _trim_spikes(mesh)
        # right at the end of a crease or the tip of a tapering step (_fair_darts) the fit
        # may smooth over what is left of the dent instead of chopping the surface up
        from scipy.spatial import cKDTree
        self.darts = cKDTree(np.asarray(darts)) if len(darts) else None
        self.queue, self.next_id, self.done, self.depth = [], 0, {}, {}
        self.no_cyl = set()
        for comp in _merge_crumbs(mesh, mesh.components(range(len(mesh.T)))):
            self._add(comp, 0)

    def _add(self, tris, depth):
        for ti in tris:
            self.mesh.owner[ti] = self.next_id
        self.queue.append(self.next_id)
        self.depth[self.next_id] = depth
        self.next_id += 1

    def _piece(self, pid):
        tris = np.nonzero(np.asarray(self.mesh.owner) == pid)[0].tolist()
        P = self.mesh.points()
        Tl = np.array([self.mesh.T[i] for i in tris])
        vid, inv = np.unique(Tl.ravel(), return_inverse=True)
        return tris, P, Tl, vid, inv.reshape(-1, 3)

    def _cut(self, pid, n, d):
        """Cut piece pid by the plane n.x = d (kept MIN_PIECE triangles from its ends)."""
        tris, P, Tl, _, _ = self._piece(pid)
        cen = np.sort(P[Tl].mean(axis=1) @ n)
        k = min(MIN_PIECE, len(cen) // 2)
        d = float(np.clip(d, cen[k - 1], cen[-k]))
        parts = self.mesh.components(self.mesh.cut(tris, n, d))
        if len(parts) < 2:
            return False
        for p in parts:
            self._add(p, self.depth[pid] + 1)
        return True

    def recut(self, pid):
        """Cut a finished region in two after all (its face was rejected). A rejected
        cylinder is first fitted again as a free-form surface instead."""
        if self.done.get(pid, {}).get("kind") == "cylinder":
            self.no_cyl.add(pid)
            self.done.pop(pid)
            self.queue.append(pid)
            return True
        tris, P, Tl, vid, _ = self._piece(pid)
        if len(tris) < 2 * MIN_PIECE:
            return False
        X = P[vid]
        c = X.mean(axis=0)
        _, _, vt = np.linalg.svd(X - c, full_matrices=False)
        if not self._cut(pid, vt[0], float(np.median(X @ vt[0]))):
            return False
        self.done.pop(pid, None)
        return True

    def _with_mirror(self, X, Tloc, vid):
        """For a region that runs smoothly across the mirror plane, add the mirror image
        of its strip next to the plane, so that the fitted surface crosses the plane at
        a right angle and meets its mirrored twin without a crease."""
        if self.axis is None:
            return X, Tloc
        ax = self.axis
        on = np.abs(X[:, ax]) < 1e-7
        if on.sum() < 2:
            return X, Tloc
        seam = False
        for t in Tloc.tolist():
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                if on[a] and on[b]:
                    e = (min(int(vid[a]), int(vid[b])), max(int(vid[a]), int(vid[b])))
                    if e not in self.ridge:
                        seam = True
        if not seam:
            return X, Tloc
        band = max(MIRROR_BAND, 0.0)
        sel = Tloc[np.abs(X[Tloc].mean(axis=1)[:, ax]) < band]
        if not len(sel):
            return X, Tloc
        used = np.unique(sel)
        ghost = used[~on[used]]
        idx = np.arange(len(X))
        idx[ghost] = len(X) + np.arange(len(ghost))
        G = X[ghost].copy()
        G[:, ax] *= -1
        Tg = idx[sel][:, [0, 2, 1]]                # mirrored: reverse the orientation
        return np.concatenate([X, G]), np.concatenate([Tloc, Tg])

    def _with_overlap(self, tris, Xf, Tf, vid, P):
        """Add the neighbours' triangles within OVERLAP of the cuts around this piece.
        Both pieces next to a cut are then fitted to the same strip of surface, so
        they meet there without a kink."""
        mesh = self.mesh
        own = set(tris)
        seam_v = {v for ti in tris for e in mesh._tri_edges(mesh.T[ti]) if e in mesh.seams for v in e}
        if not seam_v or OVERLAP <= 0:
            return Xf, Tf
        from scipy.spatial import cKDTree
        tree = cKDTree(P[sorted(seam_v)])
        extra, front = set(), set()
        for ti in tris:
            for e in mesh._tri_edges(mesh.T[ti]):
                if e in mesh.seams:
                    front |= {tj for tj in mesh.edge_tris[e] if tj not in own}
        while front:
            nxt = set()
            for tj in front:
                if tj in extra or tj in own:
                    continue
                c = P[mesh.T[tj]].mean(axis=0)
                if tree.query(c)[0] > OVERLAP:
                    continue
                extra.add(tj)
                for e in mesh._tri_edges(mesh.T[tj]):
                    if e in mesh.B and e not in mesh.seams:
                        continue                     # never across a real crease
                    nxt |= {tk for tk in mesh.edge_tris[e] if tk not in extra and tk not in own}
            front = nxt
        if not extra:
            return Xf, Tf
        loc = {int(v): k for k, v in enumerate(vid)}
        newv = []
        Te = []
        for tj in sorted(extra):
            row = []
            for v in mesh.T[tj]:
                if v not in loc:
                    loc[v] = len(Xf) + len(newv)
                    newv.append(v)
                row.append(loc[v])
            Te.append(row)
        if newv:
            Xf = np.concatenate([Xf, P[newv]])
        return Xf, np.concatenate([Tf, np.array(Te)])

    def run(self):
        while self.queue:
            pid = self.queue.pop()
            depth = self.depth[pid]
            tris, P, Tl, vid, Tloc = self._piece(pid)
            if not tris:
                continue
            X = P[vid]
            Xf, Tf = self._with_mirror(X, Tloc, vid)
            nm = len(Xf)
            Xf, Tf = self._with_overlap(tris, Xf, Tf, vid, P)
            # border vertices count more: the trim curves run there, and the neighbouring
            # face has to meet this one along them
            edge_count = defaultdict(int)
            for t in Tf.tolist():
                for k in range(3):
                    a, b = t[k], t[(k + 1) % 3]
                    edge_count[(min(a, b), max(a, b))] += 1
            weight = np.ones(len(Xf))
            for (a, b), c in edge_count.items():
                if c == 1:
                    weight[[a, b]] = BORDER_WEIGHT
            weight[len(X):] = 1.0              # the mirrored strip is guidance, not a border
            weight[nm:] = OVERLAP_WEIGHT       # so is the neighbours' strip, and it may differ
            ignore = np.zeros(len(Xf), dtype=bool)
            ignore[nm:] = True
            if self.darts is not None:
                M = Xf.copy()
                if self.axis is not None:
                    M[:, self.axis] = np.abs(M[:, self.axis])
                d, _ = self.darts.query(M, distance_upper_bound=DART_RADIUS)
                dart = np.isfinite(d)
                ignore |= dart
                weight[dart & (weight <= 1)] = DART_WEIGHT
            kind, surf, err = fit_region(Xf, Tf, weight, ignore, cylinder=pid not in self.no_cyl)
            if DEBUG:
                where = ""
                if kind == "bspline":
                    k = int(np.argmax(surf.err[:len(X)]))
                    where = f" worst at {np.round(X[k], 2)} (border {weight[k] > 1})"
                self.log(f"  piece {pid} depth {depth}: {len(tris)} tris, {kind}, err {err if kind else surf}{where}")
            if err > FIT_TOL and depth < MAX_DEPTH and len(tris) > MIN_CUT_TRIS:
                # cut in two across its longest direction
                c = X.mean(axis=0)
                _, _, vt = np.linalg.svd(X - c, full_matrices=False)
                n = vt[0]
                d = float(np.median(X @ n))
                if kind == "bspline" and float(surf.err.max()) > PEAK_TOL / 2:
                    # the error is a peak (a crease ending in the surface): cut close to
                    # it, so it ends up in a small piece and the rest stays one surface
                    w = X[int(np.argmax(surf.err[:len(X)]))] @ n
                    d = 0.3 * d + 0.7 * float(w)
                if self._cut(pid, n, d):
                    continue
            if kind is None:
                self.log(f"  region of {len(tris)} triangles not fitted ({surf})")
            elif err > FIT_TOL:
                self.log(f"  region of {len(tris)} triangles fitted to {err:.3f} mm only")
            self.done[pid] = {"kind": kind, "surf": surf, "err": err, "vid": vid, "pid": pid}

    def regions(self):
        tris = defaultdict(list)
        for ti, o in enumerate(self.mesh.owner):
            tris[o].append(ti)
        out = []
        for pid, r in self.done.items():
            r["tris"] = tris[pid]
            out.append(r)
        return out


def segment_and_fit(V, T, creases, log=print):
    """Cut the smooth mesh into regions and fit each. Returns (mesh, regions) where each
    region is dict(tris=[...], kind=..., surf=..., err=...)."""
    seg = Segmenter(V, T, creases, log)
    seg.run()
    return seg.mesh, seg.regions()


def _weld_short_edges(V, T, C, tol=0.05):
    """Merge vertices joined by an edge shorter than tol (LDU). Closing LDraw's gaps can
    leave two vertices a hair apart with needle triangles between them; smoothed, those
    become thin fins that no surface can follow."""
    T = np.asarray(T)
    parent = np.arange(len(V))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for k in range(3):
        a, b = T[:, k], T[:, (k + 1) % 3]
        for i in np.nonzero(np.linalg.norm(V[a] - V[b], axis=1) < tol)[0]:
            ra, rb = find(int(a[i])), find(int(b[i]))
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    root = np.array([find(i) for i in range(len(V))])
    if np.all(root == np.arange(len(V))):
        return V, T, C
    T = root[T]
    T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
    # two triangles on the same three vertices facing opposite ways enclose nothing
    key = defaultdict(list)
    for i, t in enumerate(T.tolist()):
        key[tuple(sorted(t))].append(i)
    drop = set()
    for idx in key.values():
        if len(idx) > 1:
            drop.update(idx[: len(idx) // 2 * 2])
    T = T[[i for i in range(len(T)) if i not in drop]]
    C = {(min(root[a], root[b]), max(root[a], root[b])) for a, b in C if root[a] != root[b]}
    # unused vertices are harmless (loop_subdivide keeps them in place)
    return V, T, C


def _ldraw_cylinders(flat):
    """The distinct cylinders of LDraw's cylinder primitives: [(point on axis, axis, r,
    the primitives' corner points)], LDU."""
    out = []
    for poly in flat.polygons:
        s = poly.surface
        if s is None or s[0] != "cyl":
            continue
        c, a, r = np.asarray(s[1], float), np.asarray(s[2], float), float(s[3])
        a = a / np.linalg.norm(a)
        for cyl in out:
            d = c - cyl[0]
            if (abs(r - cyl[2]) < 1e-3 and abs(abs(a @ cyl[1]) - 1) < 1e-6
                    and np.linalg.norm(d - (d @ cyl[1]) * cyl[1]) < 1e-3):
                break
        else:
            cyl = (c, a, r, [])
            out.append(cyl)
        cyl[3].extend(np.asarray(p, float) for p in poly.pts)
    return [(c, a, r, np.array(pts)) for c, a, r, pts in out]


def _cylinder_triangles(P, T, cylinders, tol=0.06):
    """Per triangle, the index of the LDraw cylinder primitive it belongs to (-1: none):
    its corners are corners of that primitive and it faces away from (or towards) the
    axis. Hand-modelled triangles that only touch the cylinder are left out, so the
    cylinder's patch is exactly the primitive's (and as symmetric as the part)."""
    from scipy.spatial import cKDTree
    tag = np.full(len(T), -1)
    if not cylinders or not len(T):
        return tag
    N = np.cross(P[T[:, 1]] - P[T[:, 0]], P[T[:, 2]] - P[T[:, 0]])
    N /= np.linalg.norm(N, axis=1)[:, None] + 1e-12
    G = P[T].mean(axis=1)
    for k, (c, a, r, pts) in enumerate(cylinders):
        d, _ = cKDTree(pts).query(P, distance_upper_bound=tol)
        on = np.isfinite(d)
        cand = np.nonzero((tag < 0) & on[T].all(axis=1))[0]
        if not len(cand):
            continue
        g = G[cand] - c
        u = g - np.outer(g @ a, a)
        u /= np.linalg.norm(u, axis=1)[:, None] + 1e-12
        n = N[cand]
        ok = (np.abs(n @ a) < 0.05) & (np.abs(np.einsum("ij,ij->i", n, u)) > 0.9)
        tag[cand[ok]] = k
    return tag


def _sharp_cylinders(P, T, tag, creases, cylinders):
    """Which cylinder walls to put back on their exact cylinders, and the creases that
    takes. A wall's rims (round edges square to the axis) become creases if LDraw has no
    hard line there (a head's side meeting its top). A wall whose side runs on smoothly
    into hand-modelled surface (part of the inside of a helmet) is left to the smooth
    fit: pinning it would put a ridge where the surface flows on.

    Returns (tag, extra creases)."""
    owner = defaultdict(set)
    for t, k in zip(T.tolist(), tag.tolist()):
        for i in range(3):
            a, b = t[i], t[(i + 1) % 3]
            owner[(min(a, b), max(a, b))].add(k)
    soft, rims = set(), defaultdict(set)
    for e, ks in owner.items():
        if len(ks) < 2 or max(ks) < 0 or e in creases:
            continue
        for k in ks:
            if k < 0:
                continue
            d = P[e[1]] - P[e[0]]
            if abs(d @ cylinders[k][1]) <= 1e-3 * np.linalg.norm(d):
                rims[k].add(e)
            else:
                soft.add(k)
    tag = tag.copy()
    tag[np.isin(tag, list(soft))] = -1
    extra = set().union(*(es for k, es in rims.items() if k not in soft)) if rims else set()
    return tag, extra


def _onto_cylinders(V, T, tag, cylinders):
    """Move the smooth mesh's points of each cylinder wall onto that exact cylinder
    (radially, keeping their height along the axis)."""
    if not cylinders:
        return V
    V = V.copy()
    on = defaultdict(set)
    for t, k in zip(T.tolist(), tag.tolist()):
        if k >= 0:
            for v in t:
                on[v].add(k)
    for k, (c, a, r, _) in enumerate(cylinders):
        idx = np.array([v for v, ks in on.items() if ks == {k}], dtype=int)
        if not len(idx):
            continue
        d = V[idx] - c
        h = d @ a
        rad = d - np.outer(h, a)
        V[idx] = c + np.outer(h, a) + rad * (r / (np.linalg.norm(rad, axis=1)[:, None] + 1e-12))
    return V


def smooth_cage(flat, levels=3, max_triangles=MAX_FIT_TRIANGLES):
    """The smooth mesh in mm Z-up, with its creases (fewer levels for big parts).

    The walls of LDraw's cylinder primitives (studs, stud holes, axle holes, round
    bricks, a head's side) are not left to the subdivision: they are kept sharp along
    their rims and put back on their exact cylinders, so the fit below finds true
    cylinders there (see _sharp_cylinders for the walls that are left alone).

    Also returns the mirror axis of LDraw's own mesh (see mirror_axis), or None."""
    # the curved fit still uses the old creases along LDraw lines (also flat diagonals
    # that only run close to a line): without them some faces of 30124 and 10054 fail
    # the STEP check and fall back to facets. To revisit with the fit.
    V, T, C = triangle_cage(flat, follow_min_deg=0.0)
    V, T, C = _weld_short_edges(V, T, C)
    axis = mirror_axis(_to_mm_zup(V), T)
    cylinders = _ldraw_cylinders(flat)
    tag = _cylinder_triangles(V, np.asarray(T), cylinders)
    tag, extra = _sharp_cylinders(V, np.asarray(T), tag, set(C), cylinders)
    C = set(C) | extra
    while levels > 1 and len(T) * 4 ** levels > max_triangles:
        levels -= 1
    soft = None
    for _ in range(levels):
        V, T, C, soft = loop_subdivide(V, T, C, soft, tips=True)
        tag = np.tile(tag, 4)
    V = _onto_cylinders(V, T, tag, cylinders)
    return _to_mm_zup(V), T, C, axis


def _fair_darts(V, T, C, radius=None, max_move=None):
    """Smooth away the dent where a crease stops in the middle of a surface.

    Subdivision keeps the crease line on the coarse LDraw outline right up to its end,
    while the surface around it rounds off, which leaves a small sunken dimple at the
    end (also in the smooth STL). Vertices within radius (mm, along the surface) of
    such an end (the crease lines excepted) are moved to the smoothest (biharmonic)
    surface that joins the untouched mesh around them.

    max_move: an end whose fairing would move the mesh more than this (mm) is left as
    it was: that is no dimple but a real shape (the narrow end of a raised band, a
    seam left open in LDraw's mesh), and fairing it made a bump.

    Returns (V, creases, the crease ends and tips)."""
    radius = DART_FAIR if radius is None else radius
    nb = defaultdict(list)
    for a, b in C:
        nb[a].append(b)
        nb[b].append(a)
    T = np.asarray(T)
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    E, count = np.unique(E, axis=0, return_counts=True)
    # a crease that just stops, or two creases running together into a sharp tip (the
    # top and bottom edge of a step that fades out: a raised plate flush with a dome)
    ends = []
    for v, ns in nb.items():
        if len(ns) == 1:
            ends.append(v)
        elif len(ns) == 2:
            a, b = V[ns[0]] - V[v], V[ns[1]] - V[v]
            if a @ b > np.cos(np.radians(TIP_DEG)) * np.linalg.norm(a) * np.linalg.norm(b):
                ends.append(v)
    if not ends or radius <= 0:
        return V, C, []
    from scipy.sparse.csgraph import dijkstra
    n = len(V)
    w = np.linalg.norm(V[E[:, 0]] - V[E[:, 1]], axis=1)
    G = sp.coo_matrix((w, (E[:, 0], E[:, 1])), shape=(n, n)).tocsr()
    dist = dijkstra(G, directed=False, indices=ends, limit=radius, min_only=True)
    free = np.isfinite(dist) & (dist < radius)
    # open borders, and points where the mesh is not a simple surface, stay put
    free[E[count != 2].ravel()] = False
    # the creases themselves stay, so a step that tapers to a point keeps its shape
    # (fading them out too flattened the step and left a crack where it then stopped)
    free[list(nb)] = False
    if free.sum() < 3:
        return V, C, []
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])),
                      shape=(n, n)).tocsr()
    A.data[:] = 1.0
    d = np.asarray(A.sum(1)).ravel()
    L = sp.identity(n, format="csr") - sp.diags(1.0 / np.maximum(d, 1)) @ A
    M = (L @ L).tocsr()
    fi, fx = np.nonzero(free)[0], np.nonzero(~free)[0]
    Mff, Mfx = M[fi][:, fi], M[fi][:, fx]
    V = V.copy()
    old = V[fi]
    V[fi] = spla.spsolve(Mff.tocsc(), -(Mfx @ V[fx]))
    # only where there was a real dent (sharp corners of flat faces don't move) may the
    # fit later smooth over the end
    moved = np.zeros(n)
    moved[fi] = np.linalg.norm(V[fi] - old, axis=1)
    _, _, src = dijkstra(G, directed=False, indices=ends, limit=radius, min_only=True,
                         return_predecessors=True)
    peak = defaultdict(float)
    for v in fi:
        if src[v] >= 0:
            peak[int(src[v])] = max(peak[int(src[v])], moved[v])
    if max_move is not None:
        undo = np.array([v for v in fi if src[v] >= 0 and peak[int(src[v])] > max_move], dtype=int)
        if len(undo):
            V[undo] = old[np.searchsorted(fi, undo)]
            moved[undo] = 0
            peak = {k: p for k, p in peak.items() if p <= max_move}
    return V, C, [V[v] for v in ends if peak.get(v, 0) > FIT_TOL]


# --------------------------------------------------------------------------- CAD solid

def _boundary(mesh, regions):
    """Region of each triangle, and the boundary edges between regions (or open)."""
    reg = np.full(len(mesh.T), -1)
    for ri, r in enumerate(regions):
        reg[r["tris"]] = ri
    bedges = set()
    for e, ts in mesh.edge_tris.items():
        rs = {int(reg[t]) for t in ts}
        if len(ts) != 2 or len(rs) > 1:
            bedges.add(e)
    return reg, bedges


def _chains(P, bedges):
    """Split the boundary edges into chains of vertices between corners."""
    nbr = defaultdict(list)
    for a, b in bedges:
        nbr[a].append(b)
        nbr[b].append(a)
    cos_corner = np.cos(np.radians(CORNER_DEG))
    node = set()
    for v, ns in nbr.items():
        if len(ns) != 2:
            node.add(v)
            continue
        d1, d2 = P[v] - P[ns[0]], P[ns[1]] - P[v]
        if d1 @ d2 < cos_corner * np.linalg.norm(d1) * np.linalg.norm(d2):
            node.add(v)
    used, chains = set(), []

    def walk(start, nxt):
        ch = [start, nxt]
        used.add((min(start, nxt), max(start, nxt)))
        while ch[-1] not in node:
            a, b = ch[-2], ch[-1]
            c = nbr[b][0] if nbr[b][0] != a else nbr[b][1]
            e = (min(b, c), max(b, c))
            if e in used:
                break
            used.add(e)
            ch.append(c)
        return ch

    for v in sorted(node):
        for w in nbr[v]:
            if (min(v, w), max(v, w)) not in used:
                chains.append(walk(v, w))
    # closed loops without corners (a stud's rim): give them two corners
    for e in sorted(bedges):
        if e in used:
            continue
        a, b = e
        loop = walk(a, b)       # walks around until it reaches the start edge again
        if loop[-1] == loop[0]:
            loop = loop[:-1]
        far = int(np.argmax(np.linalg.norm(P[loop] - P[loop[0]], axis=1)))
        far = max(1, min(far, len(loop) - 1))
        node.update({loop[0], loop[far]})
        chains.append(loop[:far + 1])
        chains.append(loop[far:] + [loop[0]])
    return chains


def _curve(pts):
    """One OCC curve through a polyline: line, circle arc or B-spline."""
    from OCP.GC import GC_MakeSegment, GC_MakeArcOfCircle
    from OCP.GeomAPI import GeomAPI_PointsToBSpline
    from OCP.TColgp import TColgp_Array1OfPnt
    from OCP.GeomAbs import GeomAbs_C2
    from .builder import _pnt
    a, b = pts[0], pts[-1]
    d = b - a
    L = np.linalg.norm(d)
    # short curves get a tighter tolerance, or neighbouring short edges at a sharp
    # corner can cross each other
    tol = min(CURVE_TOL, 0.01 * float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()))
    if L > 1e-9:
        t = np.clip((pts - a) @ d / L ** 2, 0, 1)
        if np.max(np.linalg.norm(a + t[:, None] * d - pts, axis=1)) <= tol:
            return GC_MakeSegment(_pnt(a), _pnt(b)).Value(), "line"
    if len(pts) >= 3:
        m = pts[len(pts) // 2]
        c = _circle_center(a, m, b)
        if c is not None:
            r = np.linalg.norm(a - c)
            n = np.cross(m - a, b - a)
            n /= np.linalg.norm(n)
            if (np.max(np.abs(np.linalg.norm(pts - c, axis=1) - r)) <= tol
                    and np.max(np.abs((pts - c) @ n)) <= tol):
                return GC_MakeArcOfCircle(_pnt(a), _pnt(m), _pnt(b)).Value(), "arc"
    arr = TColgp_Array1OfPnt(1, len(pts))
    for i, p in enumerate(pts):
        arr.SetValue(i + 1, _pnt(p))
    if len(pts) == 2:
        return GC_MakeSegment(_pnt(a), _pnt(b)).Value(), "line"
    return GeomAPI_PointsToBSpline(arr, 3, 8, GeomAbs_C2, max(tol, 1e-5)).Curve(), "bspline"


def _curve_params(curve, pts):
    """The curve's parameter at each polyline point."""
    from OCP.GeomAPI import GeomAPI_ProjectPointOnCurve
    from .builder import _pnt
    t = []
    for p in pts:
        pr = GeomAPI_ProjectPointOnCurve(_pnt(p), curve)
        t.append(pr.LowerDistanceParameter() if pr.NbPoints() else np.nan)
    t = np.array(t)
    t[0], t[-1] = curve.FirstParameter(), curve.LastParameter()
    bad = ~np.isfinite(t)
    if bad.any():
        idx = np.arange(len(t))
        t[bad] = np.interp(idx[bad], idx[~bad], t[~bad])
    return np.maximum.accumulate(t)


def _pcurve(uv, t):
    """2D curve through the uv points at the 3D curve's parameters t."""
    from OCP.Geom2d import Geom2d_BSplineCurve
    from OCP.TColgp import TColgp_Array1OfPnt2d
    from OCP.TColStd import TColStd_Array1OfReal, TColStd_Array1OfInteger
    from OCP.gp import gp_Pnt2d
    # keep strictly increasing parameters
    keep = np.concatenate([[True], np.diff(t) > 1e-9 * (t[-1] - t[0] + 1e-30)])
    keep[-1] = True
    uv, t = uv[keep], t[keep]
    if len(t) > 2 and t[-1] - t[-2] <= 1e-12:
        uv, t = np.delete(uv, -2, axis=0), np.delete(t, -2)
    # a piecewise linear curve through the points: exact at every mesh vertex, and the
    # mesh is dense enough that the chords stay on the surface within the fit tolerance
    n = len(t)
    poles = TColgp_Array1OfPnt2d(1, n)
    for i in range(n):
        poles.SetValue(i + 1, gp_Pnt2d(float(uv[i, 0]), float(uv[i, 1])))
    K, M = TColStd_Array1OfReal(1, n), TColStd_Array1OfInteger(1, n)
    for i in range(n):
        K.SetValue(i + 1, float(t[i]))
        M.SetValue(i + 1, 2 if i in (0, n - 1) else 1)
    return Geom2d_BSplineCurve(poles, K, M, 1)


class _UV:
    """Surface parameters of the vertices of a fitted region, including vertices that
    later cuts added on its border (between two of its vertices)."""

    def __init__(self, mesh, r):
        self.mesh, self.fit = mesh, r["surf"]
        self.loc = {int(v): k for k, v in enumerate(r["vid"])}

    def one(self, v):
        if v in self.loc:
            return self.fit.uv[self.loc[v]]
        a, b, t = self.mesh.parent[v]
        return (1 - t) * self.one(a) + t * self.one(b)

    def __call__(self, ch):
        # the fitted parameters of the region's vertices don't fold over, so the trim
        # loops through them can't cross themselves. Vertices added later (by cutting a
        # neighbour) are moved to the closest surface point.
        uv = np.array([self.one(int(v)) for v in ch])
        new = np.array([int(v) not in self.loc for v in ch])
        if new.any():
            saved = self.fit.uv
            self.fit.uv = uv[new]
            try:
                uv[new] = self.fit._closest(self.mesh.points()[np.asarray(ch)[new]], steps=3)
            finally:
                self.fit.uv = saved
        return uv


def _circle_center(a, m, b):
    u, v = m - a, b - a
    w = np.cross(u, v)
    ww = w @ w
    if ww < 1e-12 * (u @ u) * (v @ v):
        return None
    return a + (np.cross(w, u) * (v @ v) + np.cross(v, w) * (u @ u)) / (2 * ww)


def _bspline_surface(fit):
    from OCP.Geom import Geom_BSplineSurface
    from OCP.TColgp import TColgp_Array2OfPnt
    from OCP.TColStd import TColStd_Array1OfReal, TColStd_Array1OfInteger
    from .builder import _pnt
    Pg = fit.poles()
    poles = TColgp_Array2OfPnt(1, fit.nu, 1, fit.nv)
    for i in range(fit.nu):
        for j in range(fit.nv):
            poles.SetValue(i + 1, j + 1, _pnt(Pg[i, j]))

    def knots(t):
        u = np.unique(t)
        K, M = TColStd_Array1OfReal(1, len(u)), TColStd_Array1OfInteger(1, len(u))
        for i, x in enumerate(u):
            K.SetValue(i + 1, float(x))
            M.SetValue(i + 1, 4 if i in (0, len(u) - 1) else 1)
        return K, M
    ku, mu = knots(fit.tu)
    kv, mv = knots(fit.tv)
    return Geom_BSplineSurface(poles, ku, kv, mu, mv, 3, 3)


def build_solid(mesh, regions, facet=frozenset(), log=print):
    """Faces for the fitted regions, trimmed by shared boundary curves, as one shell.

    Regions in `facet` are written as their triangles instead (flat facets), with
    straight edges along their borders: the safety net for the rare region whose
    fitted surface OCC rejects (a crease ending in the middle of a surface).

    Returns (shell, faces, face_region, stats)."""
    from OCP.BRep import BRep_Builder
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeVertex, BRepBuilderAPI_MakeEdge
    from OCP.GC import GC_MakeSegment
    from OCP.Geom import Geom_Plane
    from OCP.gp import gp_Pln
    from OCP.TopoDS import TopoDS_Face, TopoDS_Wire, TopoDS_Shell
    from .builder import _pnt, _dir

    P = mesh.points()
    reg, bedges = _boundary(mesh, regions)
    chains = _chains(P, bedges)
    stats = defaultdict(int)
    verts, segs = {}, {}

    def vertex(v):
        if v not in verts:
            verts[v] = BRepBuilderAPI_MakeVertex(_pnt(P[v])).Vertex()
        return verts[v]

    def seg(a, b):
        """Straight edge a-b, shared by everyone who asks; (edge, runs a->b?)."""
        k = (min(a, b), max(a, b))
        if k not in segs:
            if np.linalg.norm(P[k[1]] - P[k[0]]) < 1e-9:
                segs[k] = None
            else:
                c = GC_MakeSegment(_pnt(P[k[0]]), _pnt(P[k[1]])).Value()
                e = BRepBuilderAPI_MakeEdge(c, vertex(k[0]), vertex(k[1])).Edge()
                segs[k] = (e, [k[0], k[1]], _curve_params(c, P[list(k)]))
        return segs[k], a < b

    # each chain becomes pieces: (edge, its vertices in edge direction, params, same
    # direction as the chain)
    pieces, half = [], {}
    for ci, ch in enumerate(chains):
        regs_here = {int(reg[t]) for t in mesh.edge_tris[(min(ch[0], ch[1]), max(ch[0], ch[1]))]}
        if regs_here & set(facet):
            pc = []
            for a, b in zip(ch[:-1], ch[1:]):
                sg, fw = seg(a, b)
                if sg is not None:
                    pc.append((sg[0], sg[1], sg[2], fw))
            stats["curve_polyline"] += 1
        else:
            curve, kind = _curve(P[ch])
            stats["curve_" + kind] += 1
            mk = BRepBuilderAPI_MakeEdge(curve, vertex(ch[0]), vertex(ch[-1]))
            if mk.IsDone():
                pc = [(mk.Edge(), list(ch), _curve_params(curve, P[ch]), True)]
            else:
                log(f"  edge {ci} failed ({kind}, {len(ch)} points)")
                pc = []
        pieces.append(pc)
        for a, b in zip(ch[:-1], ch[1:]):
            half[(a, b)] = (ci, True)
            half[(b, a)] = (ci, False)

    bb = BRep_Builder()
    faces, face_region = [], []

    def plane_face(c, n, wires):
        face = TopoDS_Face()
        bb.MakeFace(face, Geom_Plane(gp_Pln(_pnt(c), _dir(n))), 1e-4)
        for w in wires:
            bb.Add(face, w)
        return face

    for ri, r in enumerate(regions):
        if r["kind"] is None and ri not in facet:
            stats["skipped"] += 1
            continue
        if ri in facet:
            for ti in r["tris"]:
                t = mesh.T[ti]
                n = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
                if np.linalg.norm(n) < 1e-14:
                    continue
                w = TopoDS_Wire()
                bb.MakeWire(w)
                for k in range(3):
                    sg, fw = seg(t[k], t[(k + 1) % 3])
                    if sg is not None:
                        bb.Add(w, sg[0] if fw else sg[0].Reversed())
                w.Closed(True)
                faces.append(plane_face(P[t].mean(axis=0), n / np.linalg.norm(n), [w]))
                face_region.append(ri)
            stats["facets"] += len(r["tris"])
            continue
        # this region's boundary steps (chain, direction), in the direction of its triangles
        steps = set()
        dir_tri = {}
        for ti in r["tris"]:
            t = mesh.T[ti]
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                dir_tri[(a, b)] = t[(k + 2) % 3]
                if (min(a, b), max(a, b)) in bedges:
                    steps.add(half[(a, b)])

        def next_step(a, b):
            """The boundary step leaving b after arriving along a->b: turn around b
            through the region's triangles until the next boundary edge (so two loops
            touching at a corner stay two loops)."""
            cur = dir_tri[(a, b)]                  # triangle (a, b, cur) has edge b->cur
            for _ in range(1000):
                if (min(b, cur), max(b, cur)) in bedges:
                    return half[(b, cur)]
                cur = dir_tri.get((cur, b))        # neighbour (cur, b, d) has edge b->d
                if cur is None:
                    return None
            return None

        loops, left = [], set(steps)
        while left:
            ci, fw = min(left)
            left.discard((ci, fw))
            loop = [(ci, fw)]
            for _ in range(10000):
                ch = chains[ci] if fw else chains[ci][::-1]
                s2 = next_step(ch[-2], ch[-1])
                if s2 is None or s2 == loop[0] or s2 not in left:
                    if s2 != loop[0]:
                        stats["open_loops"] += 1
                    break
                left.discard(s2)
                loop.append(s2)
                ci, fw = s2
            loops.append(loop)
        wires = []
        for loop in loops:
            w = TopoDS_Wire()
            bb.MakeWire(w)
            for ci, fw in loop:
                for e, _, _, same in (pieces[ci] if fw else pieces[ci][::-1]):
                    bb.Add(w, e if same == fw else e.Reversed())
            w.Closed(True)
            wires.append(w)
        # surface, facing the way the triangles do
        if r["kind"] == "cylinder":
            from OCP.Geom import Geom_CylindricalSurface
            from OCP.gp import gp_Ax3
            cy = r["surf"]
            ax = gp_Ax3(_pnt(cy.c), _dir(cy.a), _dir(cy.x))
            if cy.inward:
                ax.YReverse()
            face = TopoDS_Face()
            bb.MakeFace(face, Geom_CylindricalSurface(ax, cy.r), 1e-4)
            for w in wires:
                bb.Add(face, w)
            for ci in {ci for loop in loops for ci, _ in loop}:
                for e, vs, t, _ in pieces[ci]:
                    X = P[np.asarray(vs)]
                    # a cut across the wall runs through the mesh's flat facets, a
                    # hair inside the cylinder: the edge's tolerance has to cover that
                    d = X - cy.c
                    off = np.abs(np.linalg.norm(d - np.outer(d @ cy.a, cy.a), axis=1) - cy.r)
                    bb.UpdateEdge(e, _pcurve(cy.uv(X), t), face, max(1e-4, 2 * float(off.max())))
        elif r["kind"] == "plane":
            c, n = r["surf"]
            tn = sum(np.cross(P[mesh.T[t][1]] - P[mesh.T[t][0]], P[mesh.T[t][2]] - P[mesh.T[t][0]])
                     for t in r["tris"])
            face = plane_face(c, -n if tn @ n < 0 else n, wires)
        else:
            face = TopoDS_Face()
            bb.MakeFace(face, _bspline_surface(r["surf"]), 1e-4)
            for w in wires:
                bb.Add(face, w)
            # curves of the edges in the surface's parameters, built from the fitted
            # parameters of the mesh vertices (the edges stay shared with the neighbours)
            uvs = _UV(mesh, r)
            for ci in {ci for loop in loops for ci, _ in loop}:
                for e, vs, t, _ in pieces[ci]:
                    bb.UpdateEdge(e, _pcurve(uvs(vs), t), face, 1e-4)
        faces.append(face)
        face_region.append(ri)
        stats[r["kind"]] += 1
    shell = TopoDS_Shell()
    bb.MakeShell(shell)
    for f in faces:
        bb.Add(shell, f)
    _set_tolerances(shell, faces)
    return shell, faces, face_region, dict(stats)


def _bad_after_step(shell, faces):
    """Indices of faces that are invalid after a STEP write and re-read."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from scipy.spatial import cKDTree
    from .builder import _iter, _step_roundtrip

    def centre(f):
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        c = g.CentreOfMass()
        return [c.X(), c.Y(), c.Z()]
    try:
        back = [f for f in _iter(_step_roundtrip(shell), TopAbs_FACE)]
    except Exception:
        return set()
    bad = [f for f in back if not BRepCheck_Analyzer(f).IsValid()]
    if not bad:
        return set()
    d, i = cKDTree([centre(f) for f in faces]).query([centre(f) for f in bad])
    return {int(k) for k, dist in zip(i, d) if dist < 0.01}


def _recut_bad_after_join(seg, shape, axis, facet, log):
    """Faces of the mirrored part that are invalid once written to STEP and read back
    (sewing the halves can tighten a tiny face just enough): cut their regions in two,
    or, if they are tiny (where several creases meet), add them to facet to be written
    as flat facets. Returns whether anything changed."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepGProp import BRepGProp
    from OCP.GProp import GProp_GProps
    from OCP.TopAbs import TopAbs_FACE
    from scipy.spatial import cKDTree
    from .builder import _iter, _step_roundtrip
    try:
        bad = [f for f in _iter(_step_roundtrip(shape), TopAbs_FACE) if not BRepCheck_Analyzer(f).IsValid()]
    except Exception:
        return False
    if not bad:
        return False
    P = seg.mesh.points()
    regions = seg.regions()
    cs = []
    for r in regions:
        Ta = np.array([seg.mesh.T[t] for t in r["tris"]])
        A = np.linalg.norm(np.cross(P[Ta[:, 1]] - P[Ta[:, 0]], P[Ta[:, 2]] - P[Ta[:, 0]]), axis=1)
        cs.append((P[Ta].mean(axis=1) * A[:, None]).sum(0) / max(A.sum(), 1e-30))
    tree = cKDTree(np.array(cs))
    cut = False
    for f in bad:
        g = GProp_GProps()
        BRepGProp.SurfaceProperties_s(f, g)
        c = g.CentreOfMass()
        q = np.array([c.X(), c.Y(), c.Z()])
        q[axis] = abs(q[axis])
        _, i = tree.query(q)
        pid = regions[int(i)]["pid"]
        if pid in facet:
            continue
        if g.Mass() < TINY_FACE or not seg.recut(pid):
            log(f"  face at {np.round(q, 2)} invalid after STEP once mirrored: facets")
            facet.add(pid)
        else:
            log(f"  face at {np.round(q, 2)} invalid after STEP once mirrored: cut again")
        cut = True
    return cut


def build_curved(seg, log=print, solid=True, facet=()):
    """build_solid for the segmenter's regions. A region whose face OCC rejects is cut
    in two and fitted again; only if that keeps failing (or it is already small) it is
    written as flat facets. Returns (solid, or shell if solid=False, stats)."""
    from OCP.BRepCheck import BRepCheck_Analyzer
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.ShapeFix import ShapeFix_Solid
    facet, recuts = set(facet), 0
    fallback = None
    for attempt in range(8):
        regions = seg.regions()
        fidx = {i for i, r in enumerate(regions) if r["pid"] in facet}
        shell, faces, face_region, stats = build_solid(seg.mesh, regions, fidx, log)
        bad = {face_region[i] for i, f in enumerate(faces)
               if face_region[i] not in fidx and not BRepCheck_Analyzer(f).IsValid()}
        after_step = False
        if not bad and STEP_CHECK and attempt < 5:
            # some faces are fine in memory but not once written to STEP and read back
            # (what every CAD program does): those are cut in two and fitted again, but
            # not turned into facets (they are still valid as written)
            bad = {face_region[i] for i in _bad_after_step(shell, faces)
                   if face_region[i] not in fidx}
            after_step = True
            if bad and fallback is None:
                # valid in memory: if cutting those faces again goes worse, keep this
                fallback = (shell, dict(stats), len(facet), recuts)
        if not bad:
            break
        again = False
        for i in bad:
            pid = regions[i]["pid"]
            if attempt < 5 and seg.recut(pid):
                again = True
                recuts += 1
            elif not after_step:
                facet.add(pid)
        if after_step and not again:
            if DEBUG:
                log(f"  attempt {attempt}: {len(bad)} faces bad after STEP, not cut again: "
                    f"{[(regions[i]['kind'], len(regions[i]['tris'])) for i in bad]}")
            break
        if DEBUG:
            from OCP.BRep import BRep_Tool
            from OCP.TopAbs import TopAbs_EDGE, TopAbs_WIRE
            from .builder import _iter
            log(f"  attempt {attempt}: {len(bad)} faces rejected, facets for {len(facet)} regions")
            for i, f in enumerate(faces):
                if face_region[i] in bad:
                    an = BRepCheck_Analyzer(f)
                    r = regions[face_region[i]]
                    from OCP.BRepTools import BRepTools
                    BRepTools.Write_s(f, f"/tmp/claude-0/bad_{attempt}_{i}.brep")
                    ws = [[str(x).split('.')[-1] for x in an.Result(w).StatusOnShape(f)]
                          for w in _iter(f, TopAbs_WIRE)]
                    log(f"    face {i} ({r['kind']}, {len(r['tris'])} tris, err {r['err']:.3f}): "
                        f"{[str(x).split('.')[-1] for x in an.Result(f).Status()]}, "
                        f"edge tol {BRep_Tool.MaxTolerance_s(f, TopAbs_EDGE):.3f}, wires {ws}")
        if again:
            seg.run()
    if fallback is not None and len(facet) > fallback[2]:
        shell, stats, nfacet, recuts = fallback
        facet = set(range(nfacet))
    stats["recut_regions"] = recuts
    stats["faceted_regions"] = len(facet)
    if not solid:
        return shell, stats
    shells = _split_shells(shell)
    if len(shells) > 1:
        try:
            return _solid_from_shells(shells), stats
        except Exception as e:
            log(f"  pieces not joined: {e}")
    try:
        sol = BRepBuilderAPI_MakeSolid(shell).Solid()
        fix = ShapeFix_Solid(sol)
        fix.Perform()
        return fix.Solid(), stats
    except Exception as e:
        log(f"  no solid: {e}")
        return shell, stats


# --------------------------------------------------------------------------- symmetry

SYM_TOL = 0.1        # mm: how far the mirrored part may be from the part to count as symmetric


def mirror_axis(V, T):
    """0 or 1 if the mesh is mirror symmetric across the plane x = 0 or y = 0 (most
    LEGO parts are, across x = 0), else None. Measured as the distance of each mirrored
    vertex to the surface near it, so a different triangulation on both sides is fine."""
    from scipy.spatial import cKDTree
    T = np.asarray(T)
    FN = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    VN = np.zeros_like(V)
    for k in range(3):
        np.add.at(VN, T[:, k], FN)
    used = np.unique(T)
    X, N = V[used], VN[used] / (np.linalg.norm(VN[used], axis=1)[:, None] + 1e-30)
    tree = cKDTree(X)
    for ax in (0, 1):
        M = X.copy()
        M[:, ax] *= -1
        d, i = tree.query(M)
        dp = np.abs(np.einsum("ij,ij->i", M - X[i], N[i]))
        if np.max(np.where(d < 0.3, dp, d)) <= SYM_TOL:
            return ax
    return None


def half_mesh(V, T, C, axis):
    """The half of the mesh on the positive side of the mirror plane, cut exactly along
    it. Returns (V, T, creases); the cut is an open border."""
    cm = CutMesh(V, T, C)
    n = np.zeros(3)
    n[axis] = 1.0
    cm.cut(range(len(cm.T)), n, 0.0)
    P = cm.points()
    P[np.abs(P[:, axis]) < 2e-4, axis] = 0.0          # on the plane exactly
    Ta = np.array(cm.T)
    keep = P[Ta].mean(axis=1)[:, axis] > 1e-9
    Th = Ta[keep]
    used = np.unique(Th)
    remap = -np.ones(len(P), dtype=int)
    remap[used] = np.arange(len(used))
    edges = {(min(a, b), max(a, b)) for t in Th.tolist() for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    Ch = {(int(min(remap[a], remap[b])), int(max(remap[a], remap[b]))) for a, b in cm.B if (a, b) in edges}
    on = np.abs(P[:, axis]) == 0.0
    ridge = {(int(min(remap[a], remap[b])), int(max(remap[a], remap[b])))
             for a, b in C if (min(a, b), max(a, b)) in edges and on[a] and on[b]}
    return P[used], remap[Th], Ch, ridge


def _mirror_and_join(shell, axis, tol=0.01):
    """The half shell plus its mirror image, sewn into one solid."""
    from OCP.gp import gp_Trsf, gp_Ax2, gp_Pnt, gp_Dir
    from OCP.BRepBuilderAPI import (BRepBuilderAPI_Transform, BRepBuilderAPI_Sewing,
                                    BRepBuilderAPI_MakeSolid)
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopAbs import TopAbs_SHELL
    from OCP.TopoDS import TopoDS
    from .builder import _iter
    d = [0.0, 0.0, 0.0]
    d[axis] = 1.0
    t = gp_Trsf()
    t.SetMirror(gp_Ax2(gp_Pnt(0, 0, 0), gp_Dir(*d)))
    other = BRepBuilderAPI_Transform(shell, t, True).Shape()
    sew = BRepBuilderAPI_Sewing(tol)
    sew.Add(shell)
    sew.Add(other)
    sew.Perform()
    shells = list(_iter(sew.SewedShape(), TopAbs_SHELL))
    if not shells:
        return None
    try:
        return _solid_from_shells(shells)
    except Exception:
        return None


def _split_shells(shell, tol=1e-4):
    """The connected pieces of a shell, as separate shells. A part can have pieces
    that only touch or overlap another one (solid studs standing on the flat top of
    dish 3961): one shell holding all of them is not a valid solid."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_Sewing
    from OCP.TopAbs import TopAbs_SHELL
    from .builder import _iter
    sew = BRepBuilderAPI_Sewing(tol)
    sew.Add(shell)
    sew.Perform()
    shells = list(_iter(sew.SewedShape(), TopAbs_SHELL))
    return shells if len(shells) > 1 else [shell]


def _solid_from_shells(shells):
    """One solid from closed shells: each becomes a solid, and pieces that touch or
    overlap (a stud on a plate) are fused into one."""
    from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
    from OCP.BRepAlgoAPI import BRepAlgoAPI_Fuse
    from OCP.ShapeFix import ShapeFix_Solid
    from OCP.TopoDS import TopoDS
    from OCP.TopTools import TopTools_ListOfShape
    from OCP.BRepCheck import BRepCheck_Analyzer
    from .builder import _volume
    solids = []
    for sh in shells:
        fix = ShapeFix_Solid(BRepBuilderAPI_MakeSolid(TopoDS.Shell_s(sh)).Solid())
        fix.Perform()
        solids.append(fix.Solid())
    if len(solids) == 1:
        return solids[0]
    solids.sort(key=lambda x: -abs(_volume(x)))
    args, tools = TopTools_ListOfShape(), TopTools_ListOfShape()
    args.Append(solids[0])
    for x in solids[1:]:
        tools.Append(x)
    fuse = BRepAlgoAPI_Fuse()
    fuse.SetArguments(args)
    fuse.SetTools(tools)
    fuse.SetFuzzyValue(1e-4)
    fuse.Build()
    if not fuse.IsDone():
        raise RuntimeError("could not join the pieces of the part")
    vols = [abs(_volume(x)) for x in solids]
    out = fuse.Shape()
    v = _volume(out)
    # the union is at least the biggest piece and at most all of them together; anything
    # else (a piece that is really a cavity, a shell that isn't closed) is not a fix
    if not BRepCheck_Analyzer(out).IsValid() or not max(vols) * 0.999 <= v <= sum(vols) * 1.001:
        raise RuntimeError("the pieces of the part don't join into one solid")
    return out


def _set_tolerances(shell, faces, samples=23):
    """Edge and vertex tolerances from the real gap between each edge's 3D curve and
    its curves on the faces. (OCC's SameParameter would instead re-project curves where
    the gap is larger than it likes, which can tangle trims near sharp tips.)"""
    from OCP.BRep import BRep_Builder, BRep_Tool
    from OCP.BRepAdaptor import BRepAdaptor_Curve, BRepAdaptor_Curve2d
    from OCP.TopAbs import TopAbs_EDGE
    from OCP.TopoDS import TopoDS
    from OCP.BRepLib import BRepLib
    from .builder import _iter
    bb = BRep_Builder()
    tol = {}
    for f in faces:
        F = TopoDS.Face_s(f)
        surf = BRep_Tool.Surface_s(F)
        for e in _iter(F, TopAbs_EDGE):
            E = TopoDS.Edge_s(e)
            c3 = BRepAdaptor_Curve(E)
            c2 = BRepAdaptor_Curve2d(E, F)
            t0, t1 = c3.FirstParameter(), c3.LastParameter()
            d = 0.0
            for t in np.linspace(t0, t1, samples):
                uv = c2.Value(t)
                d = max(d, c3.Value(t).Distance(surf.Value(uv.X(), uv.Y())))
            key = E.TShape().__hash__()
            tol[key] = (E, max(d, tol.get(key, (None, 0))[1]))
    for E, d in tol.values():
        bb.UpdateEdge(E, max(1.2 * d, 1e-4))
        bb.SameParameter(E, True)
        bb.SameRange(E, True)
    BRepLib.UpdateTolerances_s(shell, True)


def curved_shape(flat, log=None, symmetry=True):
    """The smooth part as a CAD solid of planes and NURBS surfaces (mm, Z up).

    Symmetric parts (most LEGO parts) are fitted on one half and mirrored, so both
    sides are exactly alike and the work is halved. If the mirrored result is not one
    valid solid, the whole part is done without symmetry.

    flat: the hi-res flattened part (meshexport.hires_flatten). Returns (shape, info)."""
    from .builder import check
    t0 = time.time()
    quiet = log or (lambda m: None)
    V, T, C, axis = smooth_cage(flat)
    V, C, darts = _fair_darts(V, T, C, max_move=DART_MAX)
    # judged on LDraw's mesh: two sides triangulated differently smooth out a few
    # tenths of a mm apart, which is no reason not to mirror
    axis = axis if symmetry else None
    shape = None
    if axis is not None:
        Vh, Th, Ch, ridge = half_mesh(V, T, C, axis)
        seg = Segmenter(Vh, Th, Ch, log=quiet, axis=axis, ridge=ridge, darts=darts)
        seg.run()
        facet = set()
        for attempt in range(4):
            half, stats = build_curved(seg, log=quiet, solid=False, facet=facet)
            shape = _mirror_and_join(half, axis)
            if shape is None or not STEP_CHECK or not _recut_bad_after_join(seg, shape, axis, facet, quiet):
                break
            seg.run()
        res = check(shape) if shape is not None else None
        if not res or not res["valid"] or res["solids"] != 1:
            quiet("  mirrored result not one valid solid: doing the whole part")
            shape = None
        else:
            # counts for the whole part
            stats = {k: (2 * v if isinstance(v, int) else v) for k, v in stats.items()}
    if shape is None:
        axis = None
        seg = Segmenter(V, T, C, log=quiet, darts=darts)
        seg.run()
        shape, stats = build_curved(seg, log=quiet)
    errs = [r["err"] for r in seg.regions() if r["kind"] == "bspline"]
    info = {**check(shape),
            "planes": stats.get("plane", 0), "nurbs_surfaces": stats.get("bspline", 0),
            "cylinders": stats.get("cylinder", 0),
            "facets": stats.get("facets", 0),
            "mirrored": "xy"[axis] if axis is not None else None,
            "max_fit_error_mm": round(max(errs), 3) if errs else 0.0,
            "seconds": round(time.time() - t0, 1)}
    if flat.print_scale != 1.0:                      # print scale (clearance.py)
        from .clearance import scale_shape
        shape = scale_shape(shape, flat.print_scale)
        info["volume_mm3"] = info.get("volume_mm3", 0) * flat.print_scale ** 3
    return shape, info


def write_curved_step(flat, path, name="part", log=None, mirror=True):
    """Write the curved smooth STEP; returns info (see curved_shape) with the file size.

    mirror: fit one half of a symmetric part and mirror it (see curved_shape)."""
    import os
    from .cli import write_step
    shape, info = curved_shape(flat, log, symmetry=mirror)
    write_step(shape, path, name)
    info["size_kb"] = os.path.getsize(path) // 1024
    return info
